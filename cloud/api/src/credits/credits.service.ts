import { BadRequestException, Injectable, Logger, ServiceUnavailableException } from '@nestjs/common';
import { createHmac, timingSafeEqual } from 'node:crypto';
import { config } from '../config.js';
import { Db, type Query } from '../db.js';

/** What a user can still spend: the sum of the credits, less what waiting and running simulations can cost at most. */
export async function balance(q: Query, user: string): Promise<{ cents: number; held: number; free: number }> {
  const r = (await q.one(
    `SELECT (SELECT coalesce(sum(cents), 0) FROM credits WHERE user_id = $1) AS cents,
            (SELECT coalesce(sum(hold), 0) FROM runs WHERE user_id = $1 AND status IN ('queued', 'running')) AS held`, user))!;
  return { cents: r.cents, held: r.held, free: Math.round((r.cents - r.held) * 100) / 100 };
}

/**
 * Buying credit with Stripe Checkout: the card is entered on Stripe's page, never here. Credit is added only when Stripe
 * confirms the payment with a signed message, whatever the browser says.
 */
@Injectable()
export class CreditsService {
  private readonly log = new Logger('Credits');
  readonly canBuy = !!(config.stripe.key && config.stripe.webhook);
  constructor(private readonly db: Db) {}

  async history(user: string) {
    const rows = await this.db.rows('SELECT cents, kind, note, created_at AS "createdAt" FROM credits WHERE user_id = $1 ORDER BY created_at DESC LIMIT 100', user);
    return { ...(await balance(this.db, user)), canBuy: this.canBuy, rows };
  }

  async checkout(user: { id: string; email: string }, dollars: number) {
    if (!this.canBuy) throw new ServiceUnavailableException('Credit cannot be bought here yet.');
    const body = new URLSearchParams({
      mode: 'payment',
      client_reference_id: user.id,
      customer_email: user.email,
      'line_items[0][quantity]': '1',
      'line_items[0][price_data][currency]': 'usd',
      'line_items[0][price_data][unit_amount]': String(dollars * 100),
      'line_items[0][price_data][product_data][name]': 'Propagon Cloud credit',
      success_url: `${config.publicUrl}/credit?paid`,
      cancel_url: `${config.publicUrl}/credit`,
    });
    const r = await fetch(`${config.stripe.api}/v1/checkout/sessions`, { method: 'POST', body, headers: { Authorization: `Bearer ${config.stripe.key}` }, signal: AbortSignal.timeout(20_000) });
    const answer = (await r.json()) as { url?: string; error?: { message?: string } };
    if (!r.ok || !answer.url) {
      this.log.error(`Stripe: ${answer.error?.message ?? r.status}`);
      throw new ServiceUnavailableException('The payment page does not answer right now. Please try again later.');
    }
    return { url: answer.url };
  }

  /** https://docs.stripe.com/webhooks: "t=<time>,v1=<HMAC-SHA256 of time.body>" */
  async webhook(raw: Buffer | undefined, header: string) {
    const parts = header.split(',').map((p) => p.split('=', 2));
    const time = parts.find(([k]) => k === 't')?.[1] ?? '';
    const good = createHmac('sha256', config.stripe.webhook).update(`${time}.`).update(raw ?? '').digest();
    const signed = parts.some(([k, v]) => k === 'v1' && /^[0-9a-f]{64}$/.test(v) && timingSafeEqual(Buffer.from(v, 'hex'), good));
    if (!this.canBuy || !raw || !signed || Math.abs(Date.now() / 1000 - Number(time)) > 300) throw new BadRequestException('The signature is wrong.');
    const event = JSON.parse(raw.toString());
    if (['checkout.session.completed', 'checkout.session.async_payment_succeeded'].includes(event.type)) {
      const s = event.data.object;
      if (s.payment_status === 'paid' && s.currency === 'usd') await this.add(s.client_reference_id, s.amount_total, 'purchase', s.id, 'Credit bought');
    }
    return { received: true };
  }

  /** Stripe sends a message again when it is not sure that it arrived; `ref` makes it count once. */
  async add(user: string, cents: number, kind: 'purchase' | 'gift', ref: string | null, note: string) {
    if (!(await this.db.one('SELECT 1 FROM users WHERE id = $1', user))) return this.log.error(`paid by an account that does not exist any more: ${ref}, ${cents} cents`);
    await this.db.run('INSERT INTO credits (user_id, cents, kind, ref, note) VALUES ($1,$2,$3,$4,$5) ON CONFLICT (ref) DO NOTHING', user, cents, kind, ref, note);
  }
}
