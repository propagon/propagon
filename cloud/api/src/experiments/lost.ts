import { OWN } from '../config.js';
import type { Query } from '../db.js';

/** How often a run or a map may lose its computer before it is given up. */
const ATTEMPTS = 2;
const SMALLER = 'The simulation ended twice without a result, most likely because it needs more memory than one run may use. Try a smaller one.';
const NOTEBOOK = 'Your notebook stopped twice before this was finished. Keep its page open while it works. If the page was open, it most likely needs more memory than the notebook has: try a smaller one.';

/**
 * Ends what no computer works on any more: what its owner stopped, and what lost its computer too often. The rest waits
 * for the next claim. `user`: only of this person. `claiming`: a computer asks for work now. Without that, a notebook
 * that lost its connection has five minutes to come back before its run fails.
 */
export async function endLost(q: Query, user?: string, claiming = false) {
  const lost = "status = 'running' AND lease_until < now() AND ($1::uuid IS NULL OR user_id = $1)", u = user ?? null;
  await q.run(`UPDATE runs SET status = 'cancelled', finished_at = now(), message = '' WHERE ${lost} AND cancel`, u);
  await q.run(`UPDATE runs SET status = 'failed', finished_at = now(), message = '', error = CASE WHEN machine = ANY($3) THEN $5 ELSE $4 END WHERE ${lost} AND attempts >= $2
    AND ($6 OR machine <> ALL($3) OR lease_until < now() - interval '5 minutes')`, u, ATTEMPTS, OWN, SMALLER, NOTEBOOK, claiming);
  await q.run(`UPDATE maps SET status = 'failed', error = $3 WHERE ${lost} AND attempts >= $2`, u, ATTEMPTS, 'This map could not be prepared, most likely because it is too large. Try a smaller one.');
}
