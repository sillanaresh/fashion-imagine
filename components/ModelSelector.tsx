'use client';

import { PICTURES_PER_DAY } from '@/lib/device-guardrails';
import { TRY_ON_MODELS, type TryOnModelId } from '@/lib/model-catalog';

type ModelSelectorProps = {
  selectedModelId: TryOnModelId;
  picturesLeft: number;
  onModelChange: (modelId: TryOnModelId) => void;
};

export default function ModelSelector({ selectedModelId, picturesLeft, onModelChange }: ModelSelectorProps) {
  return (
    <fieldset className="models">
      <legend>
        AI model
        <span>
          {picturesLeft < PICTURES_PER_DAY
            ? `${picturesLeft} of ${PICTURES_PER_DAY} pictures left today`
            : `${PICTURES_PER_DAY} pictures a day`}
        </span>
      </legend>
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
          {model.limitLabel && <em>{model.limitLabel}</em>}
        </label>
      ))}
    </fieldset>
  );
}
