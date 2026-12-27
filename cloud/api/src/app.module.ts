import { Module } from '@nestjs/common';
import { APP_GUARD } from '@nestjs/core';
import { ThrottlerGuard, ThrottlerModule } from '@nestjs/throttler';
import { AccountController } from './auth/account.controller.js';
import { AuthController } from './auth/auth.controller.js';
import { AuthGuard } from './auth/auth.guard.js';
import { AuthService } from './auth/auth.service.js';
import { CreditsController } from './credits/credits.controller.js';
import { CreditsService } from './credits/credits.service.js';
import { DbModule } from './db.js';
import { ExperimentsController } from './experiments/experiments.controller.js';
import { ExperimentsService } from './experiments/experiments.service.js';
import { Zips } from './experiments/zip.js';
import { HealthController } from './health.controller.js';
import { InternalController, WorkerGuard } from './internal/internal.controller.js';
import { MailModule } from './mail.js';
import { MapsController } from './maps/maps.controller.js';
import { FilesModule } from './storage.js';

@Module({
  imports: [DbModule, FilesModule, MailModule, ThrottlerModule.forRoot({ throttlers: [{ limit: 600, ttl: 60_000 }], errorMessage: 'Too many requests. Please wait a minute.' })],
  controllers: [HealthController, AuthController, AccountController, ExperimentsController, MapsController, CreditsController, InternalController],
  providers: [AuthService, CreditsService, ExperimentsService, Zips, WorkerGuard, { provide: APP_GUARD, useClass: ThrottlerGuard }, { provide: APP_GUARD, useClass: AuthGuard }],
})
export class AppModule {}
