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
  constructor(private readonly db: Db) {}

  @Get('health')
  async health() {
    await this.db.one('SELECT 1');
    return { ok: true };
  }

  /** What the page needs to know before anybody signs in. */
  @Get('site')
  site() {
    return { signup: config.signup, paid: config.machines.some((m) => m.centsPerHour > 0), own: config.machines.filter((m) => m.own).map(({ key, name, how }) => ({ key, name, how })), served: config.machines.some((m) => !m.own), notebook: config.notebook, google: !!config.google.id, email: !!config.smtpUrl || !config.google.id };
  }
}
