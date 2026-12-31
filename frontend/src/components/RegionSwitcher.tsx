import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useRef, useState } from 'react';
import { useRegionState } from '../lib/regionStore';

interface RegionSwitcherProps {
  compact?: boolean;
}

export function RegionSwitcher({ compact = false }: RegionSwitcherProps) {
  const { regionId, activeRegion, regions, setRegion } = useRegionState();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDocClick);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      document.removeEventListener('keydown', onKey);
    };
  }, []);

  const pick = (id: string) => {
    setRegion(id);
    setOpen(false);
  };

  return (
    <div ref={rootRef} style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
      <button
        type="button"
        className={compact ? 'btn btn--sm' : 'btn'}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`Active Maharashtra region: ${activeRegion.display_name}`}
        onClick={() => setOpen((o) => !o)}
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '0.45rem',
          whiteSpace: 'nowrap',
        }}
      >
        <span
          aria-hidden="true"
          style={{
            width: 7,
            height: 7,
            borderRadius: '50%',
            background: '#2FBF8F',
            display: 'inline-block',
            flexShrink: 0,
          }}
        />
        <span>{compact ? activeRegion.short_name : activeRegion.display_name}</span>
        <span aria-hidden="true" style={{ fontSize: '0.7em', opacity: 0.7 }}>
          {open ? '▲' : '▼'}
        </span>
      </button>

      <AnimatePresence>
        {open && (
          <motion.ul
            role="listbox"
            aria-label="Select Maharashtra region"
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.16 }}
            style={{
              position: 'absolute',
              top: 'calc(100% + 8px)',
              right: 0,
              minWidth: 255,
              margin: 0,
              padding: '6px',
              listStyle: 'none',
              background: '#111915',
              border: '1px solid rgba(236, 233, 222, 0.16)',
              borderRadius: 10,
              boxShadow: '0 14px 36px rgba(0, 0, 0, 0.5)',
              zIndex: 60,
            }}
          >
            {regions.map((r) => {
              const isSelected = r.region_id === regionId;
              const isPlanned = r.status !== 'active';
              return (
                <li key={r.region_id} role="option" aria-selected={isSelected}>
                  <button
                    type="button"
                    disabled={isPlanned}
                    onClick={() => pick(r.region_id)}
                    style={{
                      width: '100%',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '0.75rem',
                      padding: '8px 10px',
                      border: 'none',
                      borderRadius: 7,
                      cursor: isPlanned ? 'not-allowed' : 'pointer',
                      textAlign: 'left',
                      background: isSelected ? 'rgba(255, 176, 0, 0.14)' : 'transparent',
                      color: isPlanned ? 'rgba(236, 233, 222, 0.4)' : '#ECE9DE',
                    }}
                  >
                    <span style={{ display: 'flex', flexDirection: 'column', lineHeight: 1.25 }}>
                      <strong style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                        {r.short_name}{' '}
                        <span style={{ fontWeight: 400, opacity: 0.72, fontSize: '0.76rem' }}>
                          · {r.display_name}
                        </span>
                      </strong>
                      <small style={{ fontSize: '0.72rem', opacity: 0.62 }}>
                        {r.corridors.length} corridors · {r.hubs.length} hubs
                      </small>
                    </span>
                    <span
                      className="num"
                      style={{
                        fontSize: '0.74rem',
                        color: isSelected ? '#FFB000' : 'rgba(236, 233, 222, 0.75)',
                        flexShrink: 0,
                      }}
                    >
                      {isPlanned ? 'Soon' : `${r.stats.hex_count} hex`}
                    </span>
                  </button>
                </li>
              );
            })}
          </motion.ul>
        )}
      </AnimatePresence>
    </div>
  );
}