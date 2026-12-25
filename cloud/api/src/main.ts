import 'reflect-metadata';
import { ConsoleLogger, Logger } from '@nestjs/common';
import { NestFactory } from '@nestjs/core';
import type { NestExpressApplication } from '@nestjs/platform-express';
import { AppModule } from './app.module.js';
import { config } from './config.js';
import { setup } from './setup.js';

const log = new Logger('Propagon');
if (config.workerToken.length < 20 && config.machines.some((m) => !m.own)) throw new Error('WORKER_TOKEN must be set, with at least 20 random characters: openssl rand -hex 32');
const app = await NestFactory.create<NestExpressApplication>(AppModule, { bodyParser: false, logger: new ConsoleLogger({ json: process.env.NODE_ENV === 'production' }) });
setup(app);
const server = await app.listen(config.port);
server.requestTimeout = 30 * 60_000; // a large upload over a slow line
log.log(`ready at ${config.publicUrl}, sign-up: ${config.signup}, storage: ${config.storage}`);
if (!config.smtpUrl && !config.google.id) log.warn('SMTP_URL is not set: emails are written to this log and nobody receives them');
