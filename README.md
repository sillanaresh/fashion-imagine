# Fashion Imagine

An AI fitting room. Add a photo of a person and a photo of a garment, and an AI model puts the two together in one picture. Live at [fashion.nareshsilla.com](https://fashion.nareshsilla.com).

## What it does

1. Add a photo of a person and a photo of a garment. They are made smaller in the browser before they are sent.
2. Choose one of three models. Each device can make ten pictures a day, and only one of them with the most expensive model.
3. Press the button. A small model checks both photos first, and then the picture is made.
4. Compare it with the original photo, download it, or make another. Up to 12 pictures from one visit hang on a rail under the result. They stay in that browser tab until it is closed.

A generated picture is a guess. It cannot show the real size or fit, and the page says so.

## Architecture

- **Next.js App Router** renders the page and exposes `/api/try-on`, `/api/usage`, and `/api/interest`.
- **Client image preparation** compresses uploads to JPEG in-browser before sending them.
- **Server validation** checks request shape, MIME type, image byte size, and decodable image metadata before any provider call.
- **Safety review** runs a cheap multimodal reviewer before expensive generation and blocks nudity, intimate clothing, sexualized edits, and non-consensual intimate-image attempts.
- **Limits** (`lib/device-guardrails.ts`, `lib/address-limit.ts`) allow ten pictures per device per UTC day, one of them with GPT, and 30 requests per network address.
- **Interest signal** records one counted GPT-interest signal per device cookie for people who want more premium GPT generations.
- **Model catalog** lives in `lib/model-catalog.ts`, keeping provider routes allowlisted and explainable.
- **Reference preparation** sends the person and garment as native two-image references.
- **OpenRouter client** lives in `lib/openrouter.ts`, isolated from UI and request validation.

## Model Routes

Default route:

```env
OPENROUTER_IMAGE_MODEL=google/gemini-3.1-flash-image-preview

# Optional. Defaults to a low-cost image-input/text-output reviewer.
OPENROUTER_SAFETY_MODEL=google/gemini-3.1-flash-lite
```

Allowlisted routes:

- `google/gemini-3.1-flash-image-preview` - balanced default, native two-reference image flow.
- `google/gemini-2.5-flash-image` - the cheapest of the three.
- `openai/gpt-5.4-image-2` - OpenAI's model, limited to one picture a day on each device.

## Tech Stack

- Next.js 16 with TypeScript
- React 19
- One hand-written style sheet, with light and dark colours
- Sharp for server-side image metadata validation
- Zod for API request validation
- Vitest and Playwright for tests
- OpenRouter for image model access

## Getting Started

```bash
npm install
```

Create `.env.local`:

```env
OPENROUTER_API_KEY=your_api_key_here

# Optional. Defaults to the balanced route.
OPENROUTER_IMAGE_MODEL=google/gemini-3.1-flash-image-preview
```

Run locally:

```bash
npm run dev
```

Open `http://localhost:3000`.

## Scripts

```bash
npm test       # unit tests
npm run test:e2e
npm run typecheck
npm run build
npm audit
```

The E2E suite mocks `/api/try-on`, so it does not spend model credits or require `OPENROUTER_API_KEY`.

## Guardrails

The app uses three layers:

- Request validation and image decode checks before any model call.
- A strict safety-review prompt through `OPENROUTER_SAFETY_MODEL`; inconclusive review fails closed.
- Provider refusal mapping, so moderation/policy errors become the same elegant safety state in the UI.

A device can make ten pictures a day, and one of them with GPT. The count is kept in cookies, so clearing them resets it. A second limit counts requests from each network address, which slows down scripts that ignore cookies. It lives in the memory of one server process, so it is not a guarantee. Set a spending limit on the OpenRouter key: that is the only limit nobody can get around.

The interest counter is an in-memory server-process counter plus a device cookie. It is useful for local/demo tracing; replace `lib/interest-store.ts` with a durable database, KV store, or analytics event if you need reliable aggregate counts across deploys.

## When no picture can be made

The page says that the AI service is not answering when OpenRouter turns the site away. The server log gives the reason. 401 means that `OPENROUTER_API_KEY` needs a new key, and 402 means that the account needs credit.

## Privacy Note

This app does not store uploaded images. During generation, both references are sent to OpenRouter and the selected model provider. Do not describe the flow as fully private unless the deployment adds provider-side retention controls, storage guarantees, and user-facing policy text.

## Project Structure

```text
app/
  api/try-on/route.ts      API orchestration
  api/usage/route.ts       Device quota/interest status
  api/interest/route.ts    One-count-per-device interest signal
  globals.css              Colours and layout, light and dark
  layout.tsx               Metadata and root layout
  opengraph-image.png      Picture for shared links
  page.tsx                 The fitting room
components/
  ImageUploader.tsx        One photo: choose, drop, shrink, remove
  ModelSelector.tsx        The three models
  ResultDisplay.tsx        The picture, the comparison and the rail
lib/
  image-data.ts            Data URL parsing and byte accounting
  image-validation.ts      Server-side image decode validation
  device-guardrails.ts     UTC day/cookie helpers for quota and interest
  fashion-facts.ts         320 global fashion notes for the loading roller
  interest-store.ts        Replaceable in-memory interest counter
  model-catalog.ts         Model allowlist and route metadata
  openrouter.ts            OpenRouter client and response extraction
  safety.ts                Multimodal safety reviewer and refusal mapping
  try-on.ts                Prompt and reference preparation
tests/                     Unit tests
e2e/                       Playwright E2E tests
```
