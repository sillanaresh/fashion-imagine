import { expect, test, type Page, type TestInfo } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const fixtureBase64 = 'iVBORw0KGgoAAAANSUhEUgAAABQAAAAUCAIAAAAC64paAAAAI0lEQVR4nGP8z0A+YKJA76jmUc2jmkc1j2oe1TxqkwEA8rQCHfF9QJUAAAAASUVORK5CYII=';
const resultDataUrl = `data:image/png;base64,${fixtureBase64}`;

const model = { id: 'google/gemini-3.1-flash-image-preview', name: 'Google: Mock Model', referenceMode: 'native-two-image' };

test('makes a picture from two photos, compares it and downloads it', async ({ page }, testInfo) => {
  await mockTryOn(page, 200, { resultImage: resultDataUrl, model });
  await page.goto('/');
  await expect(page.getByRole('button', { name: 'Add both photos first' })).toBeDisabled();

  await uploadFixturePair(page, testInfo);
  await page.getByRole('button', { name: 'Make the picture' }).click();

  await expect(page.getByAltText('The person wearing the garment')).toBeVisible();
  await expect(page.getByText('Made by Mock Model.')).toBeVisible();
  await expect(page.getByRole('link', { name: 'Download' })).toHaveAttribute('download', 'fashion-look-1.png');

  await page.getByRole('button', { name: 'Compare' }).click();
  await expect(page.getByText('Before', { exact: true })).toBeVisible();
  await expect(page.getByText('After', { exact: true })).toBeVisible();
});

test('keeps the pictures of a visit on the rail', async ({ page }, testInfo) => {
  await mockTryOn(page, 200, { resultImage: resultDataUrl, model });
  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await page.getByRole('button', { name: 'Make the picture' }).click();
  await expect(page.getByRole('link', { name: 'Download' })).toBeVisible();
  await expect(page.locator('.rail')).toBeHidden();

  await page.getByRole('button', { name: 'Make another' }).click();
  await expect(page.getByRole('button', { name: /^Picture \d/ })).toHaveCount(2);
  await expect(page.getByRole('link', { name: 'Download' })).toHaveAttribute('download', 'fashion-look-2.png');

  // Changing a photo keeps the pictures already made.
  await page.getByRole('button', { name: 'Remove the photo of the garment' }).click();
  await expect(page.getByRole('button', { name: 'Add a photo of the garment' })).toBeDisabled();
  await page.getByRole('button', { name: /^Picture 1/ }).click();
  await expect(page.getByRole('link', { name: 'Download' })).toHaveAttribute('download', 'fashion-look-1.png');

  await page.getByRole('button', { name: 'Remove this picture' }).click();
  await expect(page.locator('.rail')).toBeHidden();
  await expect(page.getByRole('link', { name: 'Download' })).toHaveAttribute('download', 'fashion-look-2.png');
});

test('brings the picture into view on a phone', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockTryOn(page, 200, { resultImage: resultDataUrl, model }, 700);
  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await page.getByRole('button', { name: 'Make the picture' }).click();
  await expect(page.getByText('Making your picture')).toBeInViewport();
  await expect(page.getByAltText('The person wearing the garment')).toBeInViewport({ ratio: 0.9 });
});

test('puts a cut-out garment on white, not on black', async ({ page }, testInfo) => {
  let sent = '';
  await page.route('**/api/try-on', async (route) => {
    sent = (route.request().postDataJSON() as { clothingImage: string }).clothingImage;
    await route.fulfill({ json: { resultImage: resultDataUrl, model } });
  });
  await page.goto('/');
  const clear = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 40;
    return canvas.toDataURL('image/png').split(',')[1];
  });
  await page.setInputFiles('#person-upload', await writePngFixture(testInfo, 'person.png'));
  await page.setInputFiles('#garment-upload', { name: 'cut-out.png', mimeType: 'image/png', buffer: Buffer.from(clear, 'base64') });
  await page.getByRole('button', { name: 'Make the picture' }).click();
  await expect(page.getByRole('link', { name: 'Download' })).toBeVisible();

  const pixel = await page.evaluate(async (src) => {
    const image = new Image();
    image.src = src;
    await image.decode();
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d')!;
    context.drawImage(image, 0, 0);
    return [...context.getImageData(5, 5, 1, 1).data];
  }, sent);
  expect(pixel).toEqual([255, 255, 255, 255]);
});

test('says what went wrong, keeps earlier pictures and offers another try', async ({ page }, testInfo) => {
  await mockTryOn(page, 200, { resultImage: resultDataUrl, model });
  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await page.getByRole('button', { name: 'Make the picture' }).click();
  await page.getByRole('button', { name: 'Make another' }).click();
  await expect(page.getByRole('button', { name: /^Picture \d/ })).toHaveCount(2);

  await page.unroute('**/api/try-on');
  await mockTryOn(page, 500, { error: 'Mock provider failure' });
  await page.getByRole('button', { name: 'Make another' }).click();
  await expect(page.getByText('No picture this time')).toBeVisible();
  await expect(page.getByText('Mock provider failure')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Try again' })).toBeEnabled();
  await page.getByRole('button', { name: /^Picture 1/ }).click();
  await expect(page.getByAltText('The person wearing the garment')).toBeVisible();
});

test('does not blame the photos when the AI service is down', async ({ page }, testInfo) => {
  await mockTryOn(page, 503, { code: 'SERVICE_DOWN', error: 'The AI service is not answering right now. Nothing is wrong with your photos.' });
  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await page.getByRole('button', { name: 'Make the picture' }).click();
  await expect(page.getByText('No picture this time')).toBeVisible();
  await expect(page.getByText('Nothing is wrong with your photos')).toBeVisible();
  await expect(page.getByText('10 pictures a day')).toBeVisible();
});

test('explains a refusal by the safety check', async ({ page }, testInfo) => {
  await mockTryOn(page, 422, {
    code: 'SAFETY_BLOCKED',
    error: 'We cannot process this look because one of the references appears to include nudity or sexual content.',
  });
  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await page.getByRole('button', { name: 'Make the picture' }).click();
  await expect(page.getByText('We cannot use these photos')).toBeVisible();
  await expect(page.getByText('nudity or sexual content')).toBeVisible();
});

test('limits only the GPT model after its daily picture', async ({ page }, testInfo) => {
  let interestSignals = 0;
  await page.route('**/api/usage', (route) =>
    route.fulfill({ json: { gptGenerationUsedToday: true, interestRegistered: false, today: '2026-06-02' } }));
  await page.route('**/api/interest', async (route) => {
    const { interested } = route.request().postDataJSON() as { interested: boolean };
    interestSignals += interested ? 1 : 0;
    await route.fulfill({ json: { selected: interested, registered: interestSignals > 0 } });
  });

  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await expect(page.getByRole('button', { name: 'Make the picture' })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'I would like more' })).toBeHidden();

  await page.locator('input[value="openai/gpt-5.4-image-2"]').check();
  await expect(page.getByRole('button', { name: 'Choose another model' })).toBeDisabled();
  await expect(page.getByText('You have used today’s GPT picture')).toBeVisible();

  await page.getByRole('button', { name: 'I would like more' }).click();
  await expect(page.getByRole('button', { name: 'Interest noted' })).toBeEnabled();
  await page.getByRole('button', { name: 'Interest noted' }).click();
  await expect(page.getByRole('button', { name: 'I would like more' })).toBeVisible();
  expect(interestSignals).toBe(1);
});

test('counts the pictures of the day and stops at the last one', async ({ page }, testInfo) => {
  await page.route('**/api/usage', (route) => route.fulfill({ json: { picturesLeft: 2 } }));
  let left = 2;
  await page.route('**/api/try-on', (route) =>
    route.fulfill({ json: { resultImage: resultDataUrl, model, picturesLeft: (left -= 1) } }));
  await page.goto('/');
  await uploadFixturePair(page, testInfo);
  await expect(page.getByText('2 of 10 pictures left today')).toBeVisible();

  await page.getByRole('button', { name: 'Make the picture' }).click();
  await expect(page.getByText('1 of 10 pictures left today')).toBeVisible();
  await page.getByRole('button', { name: 'Make another' }).click();
  await expect(page.getByText('0 of 10 pictures left today')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Come back tomorrow for more' })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Make another' })).toBeDisabled();
  await expect(page.getByRole('link', { name: 'Download' })).toBeVisible();
});

test('refuses on the server once the day is used up', async ({ request }) => {
  const today = new Date().toISOString().slice(0, 10);
  const photo = `data:image/png;base64,${fixtureBase64}`;
  const response = await request.post('/api/try-on', {
    headers: { cookie: `fi_pictures=${today}:10` },
    data: { userImage: photo, clothingImage: photo, modelId: model.id },
  });
  expect(response.status()).toBe(429);
  expect((await response.json()).code).toBe('ALL_PICTURES_USED');
});

test('rejects a file that is not a picture', async ({ page }, testInfo) => {
  await page.goto('/');
  await page.setInputFiles('#person-upload', await writeTextFixture(testInfo, 'not-image.txt', 'not an image'));
  await expect(page.getByText('Choose an image file')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Add both photos first' })).toBeDisabled();
});

for (const width of [320, 375, 414, 768]) {
  test(`has no horizontal overflow at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/');

    const hasOverflow = await page.evaluate(() => (
      document.documentElement.scrollWidth > document.documentElement.clientWidth
    ));

    expect(hasOverflow).toBe(false);
  });
}

async function mockTryOn(page: Page, status: number, body: Record<string, unknown>, delayMs = 0) {
  await page.route('**/api/try-on', async (route) => {
    const requestBody = route.request().postDataJSON() as Record<string, unknown>;
    expect(requestBody.userImage).toEqual(expect.stringContaining('data:image/jpeg;base64,'));
    expect(requestBody.clothingImage).toEqual(expect.stringContaining('data:image/jpeg;base64,'));
    expect(requestBody.modelId).toBeTruthy();

    if (delayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }

    await route.fulfill({
      status,
      contentType: 'application/json',
      body: JSON.stringify(body),
    });
  });
}

async function uploadFixturePair(page: Page, testInfo: TestInfo) {
  const person = await writePngFixture(testInfo, 'person.png');
  const garment = await writePngFixture(testInfo, 'garment.png');

  await page.setInputFiles('#person-upload', person);
  await page.setInputFiles('#garment-upload', garment);
}

async function writePngFixture(testInfo: TestInfo, name: string) {
  const filePath = testInfo.outputPath(name);
  await mkdir(path.dirname(filePath), { recursive: true });
  await writeFile(filePath, Buffer.from(fixtureBase64, 'base64'));
  return filePath;
}

async function writeTextFixture(testInfo: TestInfo, name: string, content: string) {
  const filePath = testInfo.outputPath(name);
  await mkdir(path.dirname(filePath), { recursive: true });
  await writeFile(filePath, content);
  return filePath;
}
