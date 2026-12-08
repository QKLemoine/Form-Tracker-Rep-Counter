// Keeping the camera loop alive. The loop reschedules itself from inside each frame, so one throw
// anywhere in a frame's work (the pose model losing its WebGL context, the planner, a render) would
// otherwise stop it for good, with the page frozen on the last frame and nothing said.

/** A short description of anything thrown, for the status line. */
export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  return String(error);
}

/** Run one frame's work. A throw is passed to `report` instead of escaping, and `scheduleNext` always runs, so the loop keeps going. */
export function runFrame(work: () => void, report: (error: unknown) => void, scheduleNext: () => void): void {
  try {
    work();
  } catch (error) {
    report(error);
  } finally {
    scheduleNext();
  }
}
