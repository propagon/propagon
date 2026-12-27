import { Global, Injectable, Logger, Module } from '@nestjs/common';
import { createTransport } from 'nodemailer';
import { config } from './config.js';

/** Sends email through SMTP_URL. Without it, messages go to the log, which is enough to try the server. */
@Injectable()
export class Mail {
  private readonly log = new Logger('Mail');
  private readonly smtp = config.smtpUrl ? createTransport(config.smtpUrl) : null;

  async send(to: string, subject: string, text: string) {
    if (!this.smtp) return this.log.warn(`SMTP_URL is not set, so this email was not sent.\nTo: ${to}\nSubject: ${subject}\n\n${text}`);
    await this.smtp.sendMail({ from: config.mailFrom, to, subject, text: `${text}\n\nPropagon · Powered by JuliaSpace LLC\n${config.publicUrl}\n` });
  }

  /** Does not wait: how long an answer takes must not tell whether an address has an account. */
  later(to: string, subject: string, text: string) {
    void this.send(to, subject, text).catch((e) => this.log.error(`email not sent: ${e.message}`));
  }
}

@Global()
@Module({ providers: [Mail], exports: [Mail] })
export class MailModule {}
