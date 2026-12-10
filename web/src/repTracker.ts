// Rep-counting state machine, one instance per body side. It began as a port of
// src/analytics/rep_tracker.py but no longer matches it: Python requires the bar to hit exactly
// 100% then exactly 0%, which a noisy angle estimate often misses by a few degrees.

export interface RepConfig {
  /** At or above this percent the limb is at the top of the rep. */
  topPercent: number;
  /** At or below this percent the limb is at rest. */
  restPercent: number;
  /** Frames in a row a threshold must hold before it counts, so one stray frame can't flip the state. */
  dwellFrames: number;
  /** Anything faster than this, from leaving rest to returning, is a tracking glitch, not a rep. */
  minRepMs: number;
  /**
   * How much of the rest just before a rep to keep as its lead-in. The percent that starts a rep is
   * smoothed, so it lags the raw angle: by the time it leaves rest the limb is already part way up,
   * and velocity.ts needs the frames before that to time the lift from a fixed point of the range.
   */
  leadInMs?: number;
  /**
   * A rep that gets at least this far, percent, then returns to rest without reaching the top is a
   * failed rep (the set went to failure), not a stray movement. Never, if left out.
   */
  failedPercent?: number;
}

// A limb at rest reads several degrees either side of its usual angle, so the rest band is wider than the top band.
export const DEFAULT_REP_CONFIG: RepConfig = { topPercent: 85, restPercent: 25, dwellFrames: 2, minRepMs: 400, leadInMs: 400, failedPercent: 50 };

/**
 * - `unready`: waiting to see the limb at rest, so a rep already under way isn't counted as a full one.
 * - `rest`: at rest.
 * - `lifting`: left rest, not yet at the top.
 * - `peaked`: reached the top; returning to rest completes the rep.
 */
export type RepPhase = "unready" | "rest" | "lifting" | "peaked";

export class RepTracker<Frame> {
  /** Completed reps. */
  count = 0;
  /** Reps that got past `failedPercent` and fell back to rest without reaching the top. */
  failed = 0;
  phase: RepPhase = "unready";
  private buffer: Frame[] = [];
  /** Frames at rest within `leadInMs` of now, which become the next rep's lead-in. */
  private atRest: { frame: Frame; t: number }[] = [];
  private leadIn: Frame[] = [];
  /** The frames just before the last completed rep, at rest: its lead-in. */
  lastLeadIn: Frame[] = [];
  private startedAt = 0;
  /** The highest percent reached by the rep in progress. */
  private highest = 0;
  private topStreak = 0;
  private restStreak = 0;

  constructor(private readonly config: RepConfig = DEFAULT_REP_CONFIG) {}

  /**
   * Advance by one frame. `percent` is 0-100 through the rep. Returns the frames of the rep that
   * this frame completed (from leaving rest to returning to it), or null.
   */
  update(percent: number, frame: Frame, timeMs: number): Frame[] | null {
    const { topPercent, restPercent, dwellFrames, minRepMs } = this.config;
    this.topStreak = percent >= topPercent ? this.topStreak + 1 : 0;
    this.restStreak = percent <= restPercent ? this.restStreak + 1 : 0;
    const atTop = this.topStreak >= dwellFrames;
    const atRest = this.restStreak >= dwellFrames;

    switch (this.phase) {
      case "unready":
        if (atRest) this.rest(frame, timeMs);
        return null;
      case "rest":
        if (percent > restPercent) {
          this.phase = "lifting";
          this.buffer = [frame];
          this.startedAt = timeMs;
          this.highest = percent;
          this.leadIn = this.atRest.map((entry) => entry.frame);
          this.atRest = [];
        } else {
          this.atRest.push({ frame, t: timeMs });
          while (timeMs - this.atRest[0].t > (this.config.leadInMs ?? 0)) this.atRest.shift();
        }
        return null;
      case "lifting":
        this.buffer.push(frame);
        this.highest = Math.max(this.highest, percent);
        if (atTop) {
          this.phase = "peaked";
        } else if (atRest) {
          // Came back down without reaching the top: a failed rep if it got far enough, for long enough.
          const { failedPercent } = this.config;
          if (failedPercent !== undefined && this.highest >= failedPercent && timeMs - this.startedAt >= minRepMs) this.failed += 1;
          this.rest(frame, timeMs);
        }
        return null;
      case "peaked": {
        this.buffer.push(frame);
        if (!atRest) return null;
        const rep = this.buffer;
        this.rest(frame, timeMs);
        if (timeMs - this.startedAt < minRepMs) return null;
        this.count += 1;
        this.lastLeadIn = this.leadIn;
        return rep;
      }
    }
  }

  /** Back at rest on this frame, which starts the next rep's lead-in. */
  private rest(frame: Frame, timeMs: number): void {
    this.phase = "rest";
    this.buffer = [];
    this.atRest = [{ frame, t: timeMs }];
  }

  /** Add frames to the rep in progress without advancing the state, e.g. ones filled in across a short gap. Ignored between reps. */
  appendFrames(frames: Frame[]): void {
    if (this.phase === "lifting" || this.phase === "peaked") this.buffer.push(...frames);
  }

  /** Forget a rep in progress without touching completed reps; the next rep must start from rest. */
  abandonRep(): void {
    this.phase = "unready";
    this.buffer = [];
    this.atRest = [];
    this.topStreak = 0;
    this.restStreak = 0;
  }
}
