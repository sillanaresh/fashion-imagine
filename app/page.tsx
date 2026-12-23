'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import { Bell, WandSparkles } from 'lucide-react';
import ImageUploader, { type UploadedImage } from '@/components/ImageUploader';
import ModelSelector from '@/components/ModelSelector';
import ResultDisplay, { type Look, type ResultError, type ResultErrorCode } from '@/components/ResultDisplay';
import FashionMark from '@/components/FashionMark';
import { PICTURES_PER_DAY } from '@/lib/device-guardrails';
import { DEFAULT_TRY_ON_MODEL_ID, TRY_ON_MODELS, type TryOnModelId } from '@/lib/model-catalog';

type TryOnResponse = {
  resultImage?: string;
  error?: string;
  code?: ResultErrorCode;
  model?: { name: string };
  picturesLeft?: number;
};

type UsageResponse = {
  picturesLeft?: number;
  generationUsedToday?: boolean;
  gptGenerationUsedToday?: boolean;
  interestRegistered?: boolean;
};

const LOCAL_GPT_GENERATION_DAY_KEY = 'fashion-imagine:gpt-generation-day';
const LOCAL_INTEREST_SELECTED_KEY = 'fashion-imagine:interest-selected';

/** A picture can be a few megabytes, and all of them live in this tab's memory. */
const MOST_LOOKS = 12;

export default function Home() {
  const [person, setPerson] = useState<UploadedImage | null>(null);
  const [garment, setGarment] = useState<UploadedImage | null>(null);
  const [modelId, setModelId] = useState<TryOnModelId>(DEFAULT_TRY_ON_MODEL_ID);
  const [looks, setLooks] = useState<Look[]>([]);
  const [shownId, setShownId] = useState<number | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<ResultError | null>(null);
  const [picturesLeft, setPicturesLeft] = useState(PICTURES_PER_DAY);
  const [gptLimitUsed, setGptLimitUsed] = useState(false);
  const [interestSelected, setInterestSelected] = useState(false);
  const [isInterestSaving, setIsInterestSaving] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  const lastId = useRef(0);

  const model = useMemo(() => TRY_ON_MODELS.find((item) => item.id === modelId)!, [modelId]);
  const isGpt = model.tier === 'quality';
  const isDone = picturesLeft === 0;
  const isOverLimit = isGpt && gptLimitUsed && !isDone;
  const canGenerate = Boolean(person && garment && !isProcessing && !isOverLimit && !isDone);

  useEffect(() => {
    const usedHere = window.localStorage.getItem(LOCAL_GPT_GENERATION_DAY_KEY) === getTodayKey();
    setGptLimitUsed(usedHere);
    setInterestSelected(window.localStorage.getItem(LOCAL_INTEREST_SELECTED_KEY) === '1');

    fetch('/api/usage')
      .then((response) => (response.ok ? response.json() : null))
      .then((data: UsageResponse | null) => {
        if (!data) {
          return;
        }

        setPicturesLeft(data.picturesLeft ?? PICTURES_PER_DAY);
        setGptLimitUsed(usedHere || Boolean(data.gptGenerationUsedToday ?? data.generationUsedToday));

        if (data.interestRegistered) {
          setInterestSelected(true);
          window.localStorage.setItem(LOCAL_INTEREST_SELECTED_KEY, '1');
        }
      })
      .catch(() => undefined);
  }, []);

  // After the picture's place has taken its full size.
  useEffect(() => {
    if (isProcessing) {
      showStage(stage.current);
    }
  }, [isProcessing]);

  const makePicture = async () => {
    if (!person || !garment || !canGenerate) {
      return;
    }

    setIsProcessing(true);
    setError(null);

    try {
      const response = await fetch('/api/try-on', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ userImage: person.dataUrl, clothingImage: garment.dataUrl, modelId: model.id }),
      });
      const data = (await response.json().catch(() => ({}))) as TryOnResponse;

      if (!response.ok || !data.resultImage) {
        if (data.code === 'DAILY_LIMIT_REACHED') {
          markGptLimitUsed();
          setGptLimitUsed(true);
        }

        if (data.code === 'ALL_PICTURES_USED') {
          setPicturesLeft(0);
        }

        setError({ code: data.code || 'SYSTEM_ERROR', message: data.error || 'The picture could not be made.' });
        return;
      }

      const look: Look = {
        id: ++lastId.current,
        image: data.resultImage,
        before: person.dataUrl,
        modelName: data.model?.name || model.name,
      };
      setLooks((current) => [...current, look].slice(-MOST_LOOKS));
      setShownId(look.id);
      setPicturesLeft((current) => data.picturesLeft ?? Math.max(0, current - 1));

      if (isGpt) {
        markGptLimitUsed();
        setGptLimitUsed(true);
      }
    } catch {
      setError({ code: 'SYSTEM_ERROR', message: 'The connection was lost before the picture was ready.' });
    } finally {
      setIsProcessing(false);
    }
  };

  const removeLook = (id: number) => {
    const rest = looks.filter((look) => look.id !== id);
    setLooks(rest);
    setShownId(rest.at(-1)?.id ?? null);
  };

  const toggleInterest = async () => {
    const next = !interestSelected;
    setInterestSelected(next);
    window.localStorage.setItem(LOCAL_INTEREST_SELECTED_KEY, next ? '1' : '0');
    setIsInterestSaving(true);

    try {
      await fetch('/api/interest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ interested: next }),
      });
    } catch {
      // The button keeps its state on this device even when the count could not be sent.
    } finally {
      setIsInterestSaving(false);
    }
  };

  return (
    <main className="shell">
      <a className="brand" href="/" aria-label="Fashion Imagine home">
        <FashionMark title="" />
        Fashion Imagine
      </a>

      <div className="room">
        <div className="intro">
          <h1>Try the look before it becomes yours.</h1>
          <p>Add a photo of a person and a photo of a garment. An AI model puts the two together in one picture.</p>
        </div>

        <div className="controls">
          <div className="photos">
            <ImageUploader
              id="person-upload"
              title="The person"
              helper="Half or full body, in good light"
              kind="person"
              image={person}
              onImageChange={setPerson}
            />
            <ImageUploader
              id="garment-upload"
              title="The garment"
              helper="On its own, or worn by someone"
              kind="garment"
              image={garment}
              onImageChange={setGarment}
            />
          </div>

          <ModelSelector selectedModelId={modelId} picturesLeft={picturesLeft} onModelChange={setModelId} />

          {isOverLimit && (
            <div className="limit">
              <p>You have used today’s GPT picture on this device. You can still use the two Google models.</p>
              <button
                type="button"
                className="button"
                onClick={toggleInterest}
                disabled={isInterestSaving}
                aria-pressed={interestSelected}
              >
                <Bell size={16} strokeWidth={1.8} aria-hidden="true" />
                {interestSelected ? 'Interest noted' : 'I would like more'}
              </button>
              <small>This only adds you to a count, once for this device.</small>
            </div>
          )}

          <button type="button" className="button button--main" onClick={makePicture} disabled={!canGenerate}>
            <WandSparkles size={18} strokeWidth={1.8} aria-hidden="true" />
            {getButtonLabel({ isProcessing, isDone, isOverLimit, person, garment })}
          </button>

          <p className="privacy">
            Your photos go through OpenRouter to the AI models that check them and make the picture. This site does not
            keep them.
          </p>
        </div>

        <div className="stage-place" ref={stage}>
          <ResultDisplay
            looks={looks}
            shownId={shownId}
            isProcessing={isProcessing}
            error={error}
            canRetry={canGenerate}
            onShow={(id) => {
              setShownId(id);
              setError(null);
            }}
            onRemove={removeLook}
            onRetry={makePicture}
          />
        </div>
      </div>
    </main>
  );
}

/** On a phone the picture appears below the button, so the page goes to it. */
function showStage(element: HTMLElement | null) {
  if (!element || element.getBoundingClientRect().top < window.innerHeight * 0.4) {
    return;
  }

  const isCalm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  element.scrollIntoView({ block: 'start', behavior: isCalm ? 'auto' : 'smooth' });
}

function getTodayKey() {
  return new Date().toISOString().slice(0, 10);
}

function markGptLimitUsed() {
  window.localStorage.setItem(LOCAL_GPT_GENERATION_DAY_KEY, getTodayKey());
}

function getButtonLabel({
  isProcessing,
  isDone,
  isOverLimit,
  person,
  garment,
}: {
  isProcessing: boolean;
  isDone: boolean;
  isOverLimit: boolean;
  person: UploadedImage | null;
  garment: UploadedImage | null;
}) {
  if (isProcessing) return 'Making the picture';
  if (isDone) return 'Come back tomorrow for more';
  if (!person && !garment) return 'Add both photos first';
  if (!person) return 'Add a photo of the person';
  if (!garment) return 'Add a photo of the garment';
  if (isOverLimit) return 'Choose another model';
  return 'Make the picture';
}
