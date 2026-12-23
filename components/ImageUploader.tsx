'use client';

import { useRef, useState } from 'react';
import { Shirt, UserRound, X } from 'lucide-react';

export type UploadedImage = {
  dataUrl: string;
  name: string;
};

type ImageUploaderProps = {
  id: string;
  title: string;
  helper: string;
  image: UploadedImage | null;
  kind: 'person' | 'garment';
  onImageChange: (image: UploadedImage | null) => void;
};

export default function ImageUploader({ id, title, helper, image, kind, onImageChange }: ImageUploaderProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const Icon = kind === 'person' ? UserRound : Shirt;

  const handleFiles = async (files: FileList | null) => {
    const file = files?.[0];
    if (!file) {
      return;
    }

    setError(null);

    try {
      onImageChange(await compressImage(file));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not read this photo');
    } finally {
      // Lets the same file be chosen again.
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  return (
    <div className="photo">
      <input
        ref={fileInputRef}
        id={id}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="sr-only"
        tabIndex={-1}
        aria-label={title}
        onChange={(event) => handleFiles(event.target.files)}
      />

      <button
        type="button"
        className={`photo__drop ${isDragging ? 'is-dragging' : ''} ${image ? 'has-photo' : ''}`}
        aria-label={image ? `${title}: ${image.name}. Choose another photo` : `${title}: add a photo`}
        onClick={() => fileInputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setIsDragging(false);
          handleFiles(event.dataTransfer.files);
        }}
      >
        {image ? (
          <img src={image.dataUrl} alt="" />
        ) : (
          <>
            <Icon size={30} strokeWidth={1.4} aria-hidden="true" />
            <strong>{title}</strong>
            <span>{helper}</span>
          </>
        )}
      </button>

      {image && (
        <button
          type="button"
          className="photo__remove"
          aria-label={`Remove the photo of ${title.toLowerCase()}`}
          onClick={() => onImageChange(null)}
        >
          <X size={18} strokeWidth={1.8} aria-hidden="true" />
        </button>
      )}

      {error && (
        <p className="photo__error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

async function compressImage(file: File): Promise<UploadedImage> {
  if (!file.type.startsWith('image/')) {
    throw new Error('Choose an image file');
  }

  const source = await readFileAsDataUrl(file);
  const image = await loadImage(source);
  const { width, height } = constrainDimensions(image.naturalWidth, image.naturalHeight, 1800);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;

  const context = canvas.getContext('2d');
  if (!context) {
    throw new Error('Could not prepare this image');
  }

  // A cut-out has a clear background, which a JPEG would turn black.
  context.fillStyle = '#ffffff';
  context.fillRect(0, 0, width, height);
  context.drawImage(image, 0, 0, width, height);

  return { dataUrl: canvas.toDataURL('image/jpeg', 0.84), name: file.name };
}

function readFileAsDataUrl(file: File) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error('Could not read this file'));
    reader.readAsDataURL(file);
  });
}

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('This browser cannot open that photo. Try a JPEG or a PNG.'));
    image.src = src;
  });
}

function constrainDimensions(width: number, height: number, maxSide: number) {
  if (width <= maxSide && height <= maxSide) {
    return { width, height };
  }

  const scale = maxSide / Math.max(width, height);
  return {
    width: Math.round(width * scale),
    height: Math.round(height * scale),
  };
}
