import { Controller, Get } from '@nestjs/common';
import { ApiExcludeController } from '@nestjs/swagger';
import { SkipThrottle } from '@nestjs/throttler';
import { Public } from './auth/auth.guard.js';
import { config } from './config.js';
import { Db } from './db.js';

@ApiExcludeController()
@Public()
@SkipThrottle()
@Controller()
export class HealthController {
  private answered = 0;

  constructor(private readonly db: Db) {}

  /**
   * Asked every few seconds. The database answers the first time and then once an hour: one that sleeps without visitors,
   * and is paid or limited by the hours it is awake (Neon), would never sleep otherwise.
   */
  @Get('health')
  async health() {
    if (Date.now() - this.answered > 3_600_000) {
      await this.db.one('SELECT 1');
      this.answered = Date.now();
    }
    return { ok: true };
  }

  /** What the page needs to know before anybody signs in. */
  @Get('site')
  site() {
    return { signup: config.signup, paid: config.machines.some((m) => m.centsPerHour > 0), own: config.machines.filter((m) => m.own).map(({ key, name, how }) => ({ key, name, how })), served: config.machines.some((m) => !m.own), notebook: config.notebook, google: !!config.google.id, email: !!config.smtpUrl || !config.google.id };
  }
}
