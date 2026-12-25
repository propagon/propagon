import { Body, Controller, Get, Headers, HttpCode, Post, type RawBodyRequest, Req } from '@nestjs/common';
import { ApiExcludeEndpoint, ApiTags } from '@nestjs/swagger';
import { SkipThrottle } from '@nestjs/throttler';
import { IsInt, Max, Min } from 'class-validator';
import type { Request } from 'express';
import { Me, Public, SessionOnly } from '../auth/auth.guard.js';
import type { User } from '../auth/auth.service.js';
import { CreditsService } from './credits.service.js';

class BuyDto {
  /** US dollars. */
  @IsInt() @Min(5) @Max(1000) dollars: number;
}

@ApiTags('Credit')
@Controller('credit')
export class CreditsController {
  constructor(private readonly credits: CreditsService) {}

  /** What is left, in US cents, and what it was used for. */
  @Get()
  get(@Me() u: User) {
    return this.credits.history(u.id);
  }
  /** Starts a payment; the answer has the address of the payment page. */
  @Post('buy') @SessionOnly() @HttpCode(200)
  buy(@Me() u: User, @Body() b: BuyDto) {
    return this.credits.checkout(u, b.dollars);
  }
  @Post('webhook') @Public() @SkipThrottle() @HttpCode(200) @ApiExcludeEndpoint()
  webhook(@Req() req: RawBodyRequest<Request>, @Headers('stripe-signature') signature = '') {
    return this.credits.webhook(req.rawBody, signature);
  }
}
