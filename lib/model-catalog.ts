export type TryOnModelId =
  | 'google/gemini-3.1-flash-image-preview'
  | 'google/gemini-2.5-flash-image'
  | 'openai/gpt-5.4-image-2';

export type TryOnModel = {
  id: TryOnModelId;
  name: string;
  shortName: string;
  provider: string;
  tier: 'value' | 'balanced' | 'quality';
  /** Shown beside the model when it has a limit of its own. */
  limitLabel?: string;
  description: string;
  referenceMode: 'native-two-image';
};

export const TRY_ON_MODELS: TryOnModel[] = [
  {
    id: 'google/gemini-3.1-flash-image-preview',
    name: 'Google: Nano Banana 2',
    shortName: 'Nano Banana 2',
    provider: 'Google',
    tier: 'balanced',
    description: 'By Google. A good first try.',
    referenceMode: 'native-two-image',
  },
  {
    id: 'google/gemini-2.5-flash-image',
    name: 'Google: Nano Banana',
    shortName: 'Nano Banana',
    provider: 'Google',
    tier: 'value',
    description: 'By Google. Costs the least.',
    referenceMode: 'native-two-image',
  },
  {
    id: 'openai/gpt-5.4-image-2',
    name: 'OpenAI: GPT-5.4 Image 2',
    shortName: 'GPT-5.4 Image 2',
    provider: 'OpenAI',
    tier: 'quality',
    limitLabel: 'One a day',
    description: 'By OpenAI. Costs the most.',
    referenceMode: 'native-two-image',
  },
];

export const DEFAULT_TRY_ON_MODEL_ID: TryOnModelId = 'google/gemini-3.1-flash-image-preview';

export function findTryOnModel(modelId: string | undefined | null) {
  if (!modelId) {
    return undefined;
  }

  return TRY_ON_MODELS.find((model) => model.id === modelId);
}

export function getDefaultTryOnModel(envModelId?: string) {
  return findTryOnModel(envModelId) || findTryOnModel(DEFAULT_TRY_ON_MODEL_ID)!;
}
