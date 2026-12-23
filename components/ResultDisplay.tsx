'use client';

import { useEffect, useRef, useState } from 'react';
import { Download, RefreshCcw, Trash2 } from 'lucide-react';
import { FASHION_FACTS } from '@/lib/fashion-facts';

export type ResultErrorCode =
  | 'SAFETY_BLOCKED'
  | 'SAFETY_REVIEW_UNAVAILABLE'
  | 'DAILY_LIMIT_REACHED'
  | 'ALL_PICTURES_USED'
  | 'AI_SERVICE_ERROR'
  | 'SERVICE_DOWN'
  | 'SYSTEM_ERROR';

export type ResultError = { code: ResultErrorCode; message: string };

/** One finished picture, with the photo it was made from. */
export type Look = { id: number; image: string; before: string; modelName: string };

type ResultDisplayProps = {
  looks: Look[];
  shownId: number | null;
  isProcessing: boolean;
  error: ResultError | null;
  canRetry: boolean;
  onShow: (id: number) => void;
  onRemove: (id: number) => void;
  onRetry: () => void;
};

export default function ResultDisplay({
  looks,
  shownId,
  isProcessing,
  error,
  canRetry,
  onShow,
  onRemove,
  onRetry,
}: ResultDisplayProps) {
  const [isComparing, setIsComparing] = useState(false);
  const shown = looks.find((look) => look.id === shownId) ?? null;
  const isIdle = !isProcessing && !error;
  const rail = useRef<HTMLOListElement>(null);

  // On a phone the rail is wider than the screen, so it moves along to the picture that is shown.
  useEffect(() => {
    const list = rail.current;
    const item = list?.querySelector('[aria-current="true"]')?.parentElement;
    if (list && item) {
      list.scrollLeft = item.offsetLeft - list.offsetLeft - (list.clientWidth - item.clientWidth) / 2;
    }
  }, [shownId, looks.length, isIdle]);

  return (
    <section className="stage" aria-label="The picture">
      <div className="stage__view" aria-live="polite">
        {isProcessing && <Waiting />}

        {!isProcessing && error && (
          <div className="stage__message">
            <strong>{getErrorTitle(error.code)}</strong>
            <p>{error.message}</p>
            <button type="button" className="button" onClick={onRetry} disabled={!canRetry}>
              <RefreshCcw size={16} strokeWidth={1.8} aria-hidden="true" />
              Try again
            </button>
          </div>
        )}

        {isIdle && !shown && (
          <div className="stage__message is-empty">
            <Hanger />
            <p>Your picture will hang here.</p>
          </div>
        )}

        {isIdle && shown && !isComparing && <img src={shown.image} alt="The person wearing the garment" />}

        {isIdle && shown && isComparing && (
          <div className="stage__pair">
            <figure>
              <img src={shown.before} alt="The photo you added" />
              <figcaption>Before</figcaption>
            </figure>
            <figure>
              <img src={shown.image} alt="The person wearing the garment" />
              <figcaption>After</figcaption>
            </figure>
          </div>
        )}
      </div>

      {isIdle && shown && (
        <div className="stage__bar">
          <p>
            Made by {shown.modelName.replace(/^(Google|OpenAI): /, '')}. It is a guess, so it cannot show the real size or
            fit.
          </p>
          <div className="stage__actions">
            <button
              type="button"
              className="button"
              aria-pressed={isComparing}
              onClick={() => setIsComparing((current) => !current)}
            >
              Compare
            </button>
            <a className="button" href={shown.image} download={`fashion-look-${shown.id}.${getExtension(shown.image)}`}>
              <Download size={16} strokeWidth={1.8} aria-hidden="true" />
              Download
            </a>
            <button type="button" className="button" onClick={onRetry} disabled={!canRetry}>
              <RefreshCcw size={16} strokeWidth={1.8} aria-hidden="true" />
              Make another
            </button>
            <button type="button" className="button" aria-label="Remove this picture" onClick={() => onRemove(shown.id)}>
              <Trash2 size={16} strokeWidth={1.8} aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {looks.length > 1 && (
        <div className="rail">
          <ol ref={rail}>
            {looks.map((look, index) => (
              <li key={look.id}>
                <button
                  type="button"
                  aria-label={`Picture ${index + 1}, made by ${look.modelName}`}
                  aria-current={look.id === shownId && isIdle}
                  onClick={() => onShow(look.id)}
                >
                  <Hanger />
                  <img src={look.image} alt="" />
                </button>
              </li>
            ))}
          </ol>
          <p>These pictures stay in this tab until you close it. Download the ones you want to keep.</p>
        </div>
      )}
    </section>
  );
}

function Waiting() {
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    const startedAt = Date.now();
    const timer = window.setInterval(() => setSeconds(Math.floor((Date.now() - startedAt) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <div className="stage__message">
      <span className="is-swinging">
        <Hanger />
      </span>
      <strong>{seconds < 45 ? 'Making your picture' : 'Still working on it'}</strong>
      <p>
        {seconds < 45
          ? 'The photos are checked first, and then the picture is made.'
          : 'Some pictures take longer than others.'}{' '}
        <span className="seconds" aria-hidden="true">
          {seconds} s
        </span>
      </p>
      <p className="fact" aria-live="off">
        {FASHION_FACTS[Math.floor(seconds / 8) % FASHION_FACTS.length]}
      </p>
    </div>
  );
}

function Hanger() {
  return (
    <svg className="hanger" viewBox="0 0 64 40" fill="none" aria-hidden="true">
      <path
        d="M27 8a5 5 0 1 1 7.4 4.4C32.900 13.200 32 14.400 32 16v2L6.500 32.500A2.600 2.600 0 0 0 7.800 37.400h48.400a2.600 2.600 0 0 0 1.300-4.900L32 18"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function getExtension(dataUrl: string) {
  const type = /^data:image\/(\w+)/.exec(dataUrl)?.[1] ?? 'png';
  return type === 'jpeg' ? 'jpg' : type;
}

function getErrorTitle(code: ResultErrorCode) {
  if (code === 'SAFETY_BLOCKED' || code === 'SAFETY_REVIEW_UNAVAILABLE') return 'We cannot use these photos';
  if (code === 'DAILY_LIMIT_REACHED') return 'That was today’s GPT picture';
  if (code === 'ALL_PICTURES_USED') return 'That is all for today';
  return 'No picture this time';
}
