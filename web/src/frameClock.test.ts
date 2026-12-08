import { describe, expect, it } from "vitest";
import { FrameClock } from "./frameClock";

describe("FrameClock", () => {
  it("times a frame by when it was captured, not when its callback ran", () => {
    const clock = new FrameClock();
    // Frames captured every 33 ms, handled 5-25 ms later depending on how busy the page was.
    const captured = [1000, 1033, 1066, 1099];
    const handled = [1005, 1058, 1071, 1124];
    expect(captured.map((captureTime, i) => clock.time({ captureTime, mediaTime: 0 }, handled[i]))).toEqual(captured);
  });

  it("falls back to the media time, on the performance.now() clock", () => {
    const clock = new FrameClock();
    expect(clock.time({ mediaTime: 2 }, 5010)).toBe(5010);
    expect(clock.time({ mediaTime: 2.033 }, 5070)).toBeCloseTo(5043);
    expect(clock.time({ mediaTime: 2.066 }, 5080)).toBeCloseTo(5076);
  });

  it("lines a restarted stream up again without going backwards", () => {
    const clock = new FrameClock();
    clock.time({ mediaTime: 10 }, 1000);
    clock.time({ mediaTime: 10.033 }, 1040);
    // A new camera: its stream starts from zero again.
    expect(clock.time({ mediaTime: 0 }, 3000)).toBe(3000);
    expect(clock.time({ mediaTime: 0.033 }, 3040)).toBeCloseTo(3033);
  });

  it("uses the callback time without metadata, and always moves forward", () => {
    const clock = new FrameClock();
    expect(clock.time(undefined, 100)).toBe(100);
    expect(clock.time({ captureTime: 100, mediaTime: 0 }, 140)).toBe(101);
  });
});
