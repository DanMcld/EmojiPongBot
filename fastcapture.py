"""Fast screen capture with Apple's ScreenCaptureKit (macOS 12.3+).

macOS pushes each new frame to us, already shrunk to the size we want, instead
of us asking for a full-resolution screenshot every time.
"""
import threading

import numpy as np
import objc
import CoreMedia
import Quartz
import ScreenCaptureKit as SCK
from Foundation import NSObject

_protocol = objc.protocolNamed("SCStreamOutput")


class _FrameSink(NSObject, protocols=[_protocol]):
    """Receives frames from macOS on a background thread."""

    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, kind):
        if kind != SCK.SCStreamOutputTypeScreen:
            return
        pixels = CoreMedia.CMSampleBufferGetImageBuffer(sample)
        if pixels is None:            # "nothing changed" notifications
            return
        Quartz.CVPixelBufferLockBaseAddress(pixels, 1)       # 1 = read only
        try:
            h = Quartz.CVPixelBufferGetHeight(pixels)
            w = Quartz.CVPixelBufferGetWidth(pixels)
            row = Quartz.CVPixelBufferGetBytesPerRow(pixels)
            raw = Quartz.CVPixelBufferGetBaseAddress(pixels).as_buffer(row * h)
            frame = np.frombuffer(raw, np.uint8).reshape(h, row // 4, 4)[:, :w, :3].copy()
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(pixels, 1)
        with self.ready:
            self.frame = frame
            self.count += 1
            self.ready.notify_all()


def _wait(start, what):
    """Call an Apple function that reports back through a completion handler."""
    done, result = threading.Event(), []

    def handler(*args):
        result.extend(args)
        done.set()

    start(handler)
    if not done.wait(5):
        raise RuntimeError(f"timed out while {what}")
    if result and result[-1] is not None:       # the last argument is the error
        raise RuntimeError(f"{what}: {result[-1]}")
    return result


class StreamCapture:
    def __init__(self, region, size):
        """region = (x, y, w, h) in screen points; size = (width, height) wanted."""
        x, y, w, h = region
        content = _wait(SCK.SCShareableContent.getShareableContentWithCompletionHandler_,
                        "listing displays")[0]
        main = Quartz.CGMainDisplayID()
        display = next(d for d in content.displays() if d.displayID() == main)
        only = SCK.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
        config = SCK.SCStreamConfiguration.alloc().init()
        config.setSourceRect_(Quartz.CGRectMake(x, y, w, h))
        config.setWidth_(size[0])
        config.setHeight_(size[1])
        config.setPixelFormat_(0x42475241)                   # 'BGRA'
        config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, 60))
        config.setQueueDepth_(3)
        config.setShowsCursor_(False)

        self.sink = _FrameSink.alloc().init()
        self.sink.ready = threading.Condition()
        self.sink.frame, self.sink.count = None, 0
        self.seen = 0
        self.stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(
            only, config, None)
        ok, error = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self.sink, SCK.SCStreamOutputTypeScreen, None, None)
        if not ok:
            raise RuntimeError(f"adding output: {error}")
        _wait(self.stream.startCaptureWithCompletionHandler_, "starting capture")
        try:
            if self.grab(timeout=2) is None:
                raise RuntimeError("no frames arrived")
        except Exception:
            self.close()
            raise

    def grab(self, timeout=0.1):
        """Wait for a frame newer than the last one (or give back the last one)."""
        with self.sink.ready:
            self.sink.ready.wait_for(lambda: self.sink.count != self.seen, timeout)
            self.seen = self.sink.count
            return self.sink.frame

    def close(self):
        try:
            _wait(self.stream.stopCaptureWithCompletionHandler_, "stopping capture")
        except RuntimeError:
            pass
