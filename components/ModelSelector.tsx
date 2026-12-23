'use client';

import { TRY_ON_MODELS, type TryOnModelId } from '@/lib/model-catalog';

type ModelSelectorProps = {
  selectedModelId: TryOnModelId;
  onModelChange: (modelId: TryOnModelId) => void;
};

export default function ModelSelector({ selectedModelId, onModelChange }: ModelSelectorProps) {
  return (
    <fieldset className="models">
      <legend>AI model</legend>
      {TRY_ON_MODELS.map((model) => (
        <label key={model.id}>
          <input
            type="radio"
            name="modelId"
            value={model.id}
            checked={selectedModelId === model.id}
            onChange={() => onModelChange(model.id)}
          />
          <span>
            <strong>{model.shortName}</strong>
            <small>{model.description}</small>
          </span>
          <em>{model.limitLabel}</em>
        </label>
      ))}
    </fieldset>
  );
}
