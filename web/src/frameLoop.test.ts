import { describe, expect, it } from "vitest";
import { errorMessage, runFrame } from "./frameLoop";

describe("runFrame", () => {
  it("keeps the loop going and reports the error when a frame's planner throws", () => {
    const tracked: number[] = [];
    const messages: string[] = [];
    let scheduled = 0;
    const updatePlans = (frame: number) => {
      if (frame === 2) throw new RangeError("dose must be finite");
    };
    for (let frame = 1; frame <= 4; frame++) {
      runFrame(
        () => {
          tracked.push(frame);
          updatePlans(frame);
        },
        (error) => messages.push(errorMessage(error)),
        () => scheduled++,
      );
    }
    expect(tracked).toEqual([1, 2, 3, 4]);
    expect(scheduled).toBe(4);
    expect(messages).toEqual(["dose must be finite"]);
  });

  it("still schedules the next frame if reporting throws too", () => {
    let scheduled = 0;
    expect(() =>
      runFrame(
        () => {
          throw new Error("frame");
        },
        () => {
          throw new Error("report");
        },
        () => scheduled++,
      ),
    ).toThrow("report");
    expect(scheduled).toBe(1);
  });

  it("describes anything thrown", () => {
    expect(errorMessage(new TypeError("x is null"))).toBe("x is null");
    expect(errorMessage(new Error())).toBe("Error");
    expect(errorMessage("lost context")).toBe("lost context");
  });
});
