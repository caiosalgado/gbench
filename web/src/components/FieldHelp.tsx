import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { HelpCircle } from 'lucide-react';

interface FieldHelpProps {
  title: string;
  text: string;
}

export function FieldHelp({ title, text }: FieldHelpProps) {
  const [open, setOpen] = useState(false);
  const btnRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    if (!open || !btnRef.current || !popRef.current) return;

    const updatePosition = () => {
      const btn = btnRef.current;
      const pop = popRef.current;
      if (!btn || !pop) return;

      const rect = btn.getBoundingClientRect();
      const popW = pop.offsetWidth || 288;
      const popH = pop.offsetHeight || 120;
      const vw = document.documentElement.clientWidth;
      const vh = document.documentElement.clientHeight;
      const margin = 8;

      let left = rect.left;
      if (left + popW > vw - margin) {
        left = vw - popW - margin;
      }
      if (left < margin) {
        left = margin;
      }

      let top = rect.bottom + 6;
      if (top + popH > vh - margin && rect.top - popH - 6 >= margin) {
        top = rect.top - popH - 6;
      } else if (top + popH > vh - margin) {
        top = Math.max(margin, vh - popH - margin);
      }

      pop.style.top = `${Math.round(top)}px`;
      pop.style.left = `${Math.round(left)}px`;
    };

    updatePosition();
    window.addEventListener('resize', updatePosition);
    window.addEventListener('scroll', updatePosition, true);
    return () => {
      window.removeEventListener('resize', updatePosition);
      window.removeEventListener('scroll', updatePosition, true);
    };
  }, [open, title, text]);

  useEffect(() => {
    if (!open) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
      }
    };
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !btnRef.current?.contains(target) &&
        !popRef.current?.contains(target)
      ) {
        setOpen(false);
      }
    };

    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('mousedown', onPointerDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('mousedown', onPointerDown);
    };
  }, [open, title, text]);

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        aria-expanded={open}
        aria-label={`Help: ${title}`}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        className={`inline-flex items-center justify-center rounded-full p-0.5 transition-colors cursor-pointer ${
          open
            ? 'text-[var(--accent)] bg-[var(--accent-soft)]'
            : 'text-[var(--ink-muted)] hover:text-[var(--accent)]'
        }`}
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {open &&
        createPortal(
          <div
            ref={popRef}
            role="dialog"
            aria-label={title}
            className="fixed z-50 w-72 max-w-[calc(100vw-16px)] max-h-[calc(100vh-16px)] overflow-y-auto rounded-md panel-elevated border border-[var(--border-strong)] shadow-xl p-3 text-left"
          >
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="text-[11px] font-mono font-semibold text-[var(--accent)] truncate">
                {title}
              </span>
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="Close help"
                className="text-[10px] font-mono text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer shrink-0"
              >
                ESC
              </button>
            </div>
            <p className="text-[11px] leading-relaxed text-[var(--ink-primary)]">{text}</p>
          </div>,
          document.body,
        )}
    </>
  );
}
