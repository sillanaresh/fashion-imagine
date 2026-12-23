import { NextRequest, NextResponse } from 'next/server';
import { z } from 'zod';
import { getDefaultTryOnModel, findTryOnModel } from '@/lib/model-catalog';
import { getImageDataUrlByteLength, isSupportedImageDataUrl } from '@/lib/image-data';
import { assertReadableImage, ImageValidationError } from '@/lib/image-validation';
import { generateTryOnImage, isServiceProblem, OpenRouterError } from '@/lib/openrouter';
import {
  GENERATION_LIMIT_COOKIE,
  PICTURES_COOKIE,
  PICTURES_PER_DAY,
  countPicturesToday,
  getCookieOptions,
  getUtcDayKey,
  secondsUntilNextUtcDay,
} from '@/lib/device-guardrails';
import { takeTurn } from '@/lib/address-limit';
import {
  SafetyReviewError,
  getElegantSafetyMessage,
  isLikelySafetyRefusal,
  reviewTryOnSafety,
} from '@/lib/safety';
import { buildVirtualTryOnPrompt, prepareTryOnReferences } from '@/lib/try-on';

const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY;
const SERVER_DEFAULT_MODEL_ID = process.env.OPENROUTER_IMAGE_MODEL;
const MAX_COMBINED_IMAGE_BYTES = 7.5 * 1024 * 1024;

const tryOnRequestSchema = z.object({
  userImage: z.string().refine(isSupportedImageDataUrl, {
    message: 'User image must be a JPEG, PNG, or WebP data URL',
  }),
  clothingImage: z.string().refine(isSupportedImageDataUrl, {
    message: 'Clothing image must be a JPEG, PNG, or WebP data URL',
  }),
  modelId: z.string().optional(),
});

export async function POST(req: NextRequest) {
  try {
    const today = getUtcDayKey();
    const body = await readJson(req);
    const parsed = tryOnRequestSchema.safeParse(body);

    if (!parsed.success) {
      return NextResponse.json(
        {
          code: 'INVALID_REQUEST',
          error: parsed.error.issues[0]?.message || 'Invalid try-on request',
        },
        { status: 400 }
      );
    }

    const { userImage, clothingImage, modelId } = parsed.data;
    const requestedModel = modelId
      ? findTryOnModel(modelId)
      : getDefaultTryOnModel(SERVER_DEFAULT_MODEL_ID);

    if (!requestedModel) {
      return NextResponse.json(
        { code: 'INVALID_MODEL', error: 'Unsupported image model selected' },
        { status: 400 }
      );
    }

    const picturesMade = countPicturesToday(req.cookies.get(PICTURES_COOKIE)?.value, today);

    if (picturesMade >= PICTURES_PER_DAY) {
      return NextResponse.json(
        {
          code: 'ALL_PICTURES_USED',
          error: `This device has made its ${PICTURES_PER_DAY} pictures for today. Please come back tomorrow.`,
        },
        { status: 429 }
      );
    }

    const isPremiumModel = requestedModel.tier === 'quality';

    if (isPremiumModel && req.cookies.get(GENERATION_LIMIT_COOKIE)?.value === today) {
      return NextResponse.json(
        {
          code: 'DAILY_LIMIT_REACHED',
          error: 'You have used today’s GPT picture on this device. You can still use the two Google models.',
        },
        { status: 429 }
      );
    }

    const totalImageBytes = getImageDataUrlByteLength(userImage)
      + getImageDataUrlByteLength(clothingImage);

    if (totalImageBytes > MAX_COMBINED_IMAGE_BYTES) {
      return NextResponse.json(
        {
          code: 'PAYLOAD_TOO_LARGE',
          error: 'Images are too large. Please use smaller images with a combined size under 7.5MB.',
        },
        { status: 413 }
      );
    }

    if (!OPENROUTER_API_KEY) {
      return NextResponse.json(
        { code: 'CONFIGURATION_ERROR', error: 'OpenRouter API key is not configured' },
        { status: 500 }
      );
    }

    await Promise.all([
      assertReadableImage(userImage, 'User'),
      assertReadableImage(clothingImage, 'Clothing'),
    ]);

    const preparedReferences = await prepareTryOnReferences({
      userImage,
      clothingImage,
    });

    // Taken last, so a request that costs nothing does not use a turn.
    if (!takeTurn(getAddress(req), today)) {
      return NextResponse.json(
        {
          code: 'ALL_PICTURES_USED',
          error: 'Too many pictures were asked for from this network today. Please come back tomorrow.',
        },
        { status: 429 }
      );
    }

    const safety = await reviewTryOnSafety({
      apiKey: OPENROUTER_API_KEY,
      images: preparedReferences.images,
    });

    if (safety.decision === 'block') {
      return NextResponse.json(
        {
          code: 'SAFETY_BLOCKED',
          category: safety.category,
          error: safety.userMessage || getElegantSafetyMessage(),
        },
        { status: 422 }
      );
    }

    const prompt = buildVirtualTryOnPrompt(requestedModel);
    const generation = await generateTryOnImage({
      apiKey: OPENROUTER_API_KEY,
      model: requestedModel,
      prompt,
      images: preparedReferences.images,
    });

    const response = NextResponse.json({
      resultImage: generation.resultImage,
      analysis: generation.analysis,
      model: {
        id: requestedModel.id,
        name: requestedModel.name,
        referenceMode: requestedModel.referenceMode,
      },
      picturesLeft: PICTURES_PER_DAY - picturesMade - 1,
      success: true,
    });

    response.cookies.set(
      PICTURES_COOKIE,
      `${today}:${picturesMade + 1}`,
      getCookieOptions(secondsUntilNextUtcDay())
    );

    if (isPremiumModel) {
      response.cookies.set(
        GENERATION_LIMIT_COOKIE,
        today,
        getCookieOptions(secondsUntilNextUtcDay())
      );
    }

    return response;
  } catch (error) {
    if (
      (error instanceof OpenRouterError || error instanceof SafetyReviewError)
      && isServiceProblem(error.status)
      // Some models report a refusal as a failure of their own.
      && !(error.status >= 500 && isLikelySafetyRefusal(error.message))
    ) {
      // 401 means that the key in OPENROUTER_API_KEY needs replacing, and 402 that the account needs credit.
      console.error(`OpenRouter turned the site away (${error.status}):`, error.message);
      return NextResponse.json(
        {
          code: 'SERVICE_DOWN',
          error: 'The AI service is not answering right now. Nothing is wrong with your photos. Please try again later.',
        },
        { status: 503 }
      );
    }

    if (error instanceof OpenRouterError) {
      console.error('OpenRouter try-on generation failed:', error.message);
      if (isLikelySafetyRefusal(error.message)) {
        return NextResponse.json(
          {
            code: 'SAFETY_BLOCKED',
            error: getElegantSafetyMessage(),
          },
          { status: 422 }
        );
      }

      return NextResponse.json(
        { code: 'AI_SERVICE_ERROR', error: error.message },
        { status: error.status }
      );
    }

    if (error instanceof SafetyReviewError) {
      console.error('Safety review failed:', error.message);
      return NextResponse.json(
        {
          code: 'SAFETY_REVIEW_UNAVAILABLE',
          error: 'The safety review could not confidently clear these references. Please try again with clear, non-explicit fashion images.',
        },
        { status: error.status }
      );
    }

    if (error instanceof ImageValidationError) {
      return NextResponse.json(
        { code: 'IMAGE_VALIDATION_ERROR', error: error.message },
        { status: error.status }
      );
    }

    console.error('Virtual try-on error:', error instanceof Error ? error.message : error);
    return NextResponse.json(
      { code: 'SERVER_ERROR', error: 'Failed to process virtual try-on' },
      { status: 500 }
    );
  }
}

/** Vercel writes this header itself, so a visitor cannot choose its value. */
function getAddress(req: NextRequest) {
  return req.headers.get('x-real-ip') ?? 'unknown';
}

async function readJson(req: NextRequest) {
  try {
    return await req.json();
  } catch {
    return null;
  }
}
