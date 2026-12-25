import { ValidationPipe } from '@nestjs/common';
import type { NestExpressApplication } from '@nestjs/platform-express';
import { DocumentBuilder, SwaggerModule } from '@nestjs/swagger';
import express, { type NextFunction, type Request, type Response } from 'express';
import helmet from 'helmet';
import { resolve } from 'node:path';
import { config } from './config.js';

/** Everything between the network and the controllers; the tests use it too. */
export function setup(app: NestExpressApplication) {
  app.set('trust proxy', config.proxies);
  app.disable('x-powered-by');
  app.use(helmet({ contentSecurityPolicy: { directives: { 'img-src': ["'self'", 'data:', 'blob:'], 'upgrade-insecure-requests': null } }, strictTransportSecurity: false }));
  // Files are streamed to the storage, so only JSON is ever read into memory
  app.use(['/api/internal', '/api/mine'], express.json({ limit: '20mb' }));
  // the signature of a payment message is made of its exact bytes
  app.use('/api/credit/webhook', express.json({ limit: '1mb', verify: (req, _res, buf) => void ((req as unknown as { rawBody: Buffer }).rawBody = buf) }));
  app.use('/api', express.json({ limit: '3mb' }));
  app.setGlobalPrefix('api');
  app.useGlobalPipes(
    new ValidationPipe({ whitelist: true, forbidNonWhitelisted: true, transform: true, stopAtFirstError: true }),
  );
  app.enableShutdownHooks();

  const doc = new DocumentBuilder()
    .setTitle('Propagon Cloud')
    .setDescription('Run Propagon simulations on a server and keep the results. Make an API token on your account page and send it as "Authorization: Bearer <token>".')
    .setVersion('1')
    .addBearerAuth()
    .addSecurityRequirements('bearer')
    .build();
  SwaggerModule.setup('api/docs', app, () => SwaggerModule.createDocument(app, doc), { jsonDocumentUrl: 'api/openapi.json' });

  if (config.webDirs.length) {
    for (const dir of config.webDirs) app.use(express.static(resolve(dir)));
    app.use((req: Request, res: Response, next: NextFunction) => {
      if (req.method !== 'GET' || req.path.startsWith('/api') || req.path.includes('.')) return next();
      res.sendFile(resolve(config.webDirs[0], 'index.html'));
    });
  }
}
