/**
 * Unique, crisp custom SVG icon set for Living Mind V3 inside DeepSeek Harness.
 * Every Living Mind tool & UI surface gets its own distinct, unmistakable silhouette.
 */
import type { ReactElement } from 'react'

interface IconProps {
  readonly size?: number
  readonly className?: string
}

const baseProps = (size: number) => ({
  width: size,
  height: size,
  viewBox: '0 0 18 18',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.5,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true as const,
  style: { flexShrink: 0, display: 'block' },
})

/** Signature Living Mind Neural-Cartridge Core icon (sidebar, Hub header, composer pill). */
export function LivingMindBrainIcon({ size = 16 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <path d="M9 2.2c-2.5 0-4.2 1.5-4.4 3.6-1.3.5-2.1 1.7-2.1 3.1 0 1.5.9 2.8 2.3 3.3.4 1.9 2 3.3 4.2 3.3s3.8-1.4 4.2-3.3c1.4-.5 2.3-1.8 2.3-3.3 0-1.4-.8-2.6-2.1-3.1C13.2 3.7 11.5 2.2 9 2.2z" />
      <path d="M9 2.4v13.1" />
      <circle cx="6.4" cy="7.5" r="1.1" fill="currentColor" stroke="none" />
      <circle cx="11.6" cy="10.4" r="1.1" fill="currentColor" stroke="none" />
      <path d="M6.4 7.5L9 9l2.6 1.4" />
    </svg>
  )
}

/** Unique Icon 1 (`lm_route_lobes`): Synapse Fork Router waking matching cartridges. */
export function LobeRouteIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <circle cx="3.5" cy="9" r="1.8" />
      <circle cx="14.2" cy="4.2" r="1.8" />
      <circle cx="14.2" cy="13.8" r="1.8" />
      <path d="M5.3 9h2.6c1.5 0 2-4.8 4.5-4.8M7.9 9c1.5 0 2 4.8 4.5 4.8" />
    </svg>
  )
}

/** Unique Icon 2 (`lm_vault_search`): HippoRAG 2 Red-String Pinboard Graph. */
export function VaultPinboardIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <rect x="2.2" y="2.6" width="13.6" height="12.8" rx="2.4" />
      <circle cx="6" cy="6.6" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="12" cy="6.2" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="9.2" cy="11.8" r="1.2" fill="currentColor" stroke="none" />
      <path d="M6 6.6l6-.4-2.8 5.6L6 6.6z" />
    </svg>
  )
}

/** Unique Icon 3 (`lm_verify_quotes`): Exact Word-for-Word Quote Seal Shield. */
export function QuoteShieldIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <path d="M9 1.8l5.6 2.3v4.4c0 3.7-2.4 6.5-5.6 7.6-3.2-1.1-5.6-3.9-5.6-7.6V4.1L9 1.8z" />
      <path d="M6.4 9.1l1.8 1.8 3.6-3.9" />
    </svg>
  )
}

/** Unique Icon 4 (`lm_memorize`): Spark Cartridge Imprint (Save & Study). */
export function MemorizeSparkIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <rect x="3" y="4.5" width="9.5" height="11" rx="2" />
      <path d="M5.4 8.2h4.7M5.4 11h3.2" />
      <path d="M14.2 1.8l.6 1.8 1.8.6-1.8.6-.6 1.8-.6-1.8-1.8-.6 1.8-.6.6-1.8z" fill="currentColor" stroke="none" />
    </svg>
  )
}

/** Unique Icon 5 (`lm_manage_lobes`): Cartridge Rack & Sliders. */
export function CartridgeRackIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <rect x="2.2" y="2.8" width="13.6" height="3.6" rx="1.2" />
      <rect x="2.2" y="7.4" width="13.6" height="3.6" rx="1.2" />
      <rect x="2.2" y="12" width="13.6" height="3.2" rx="1.2" />
      <circle cx="12.5" cy="4.6" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="5.5" cy="9.2" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="10.2" cy="13.6" r="0.9" fill="currentColor" stroke="none" />
    </svg>
  )
}

/** Unique Icon 6 (`lm_run_sleep_study`): Sleep-Time Consolidation Moon + Spark. */
export function SleepStudyMoonIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <path d="M13.8 11.2A5.8 5.8 0 016.8 4.2a5.8 5.8 0 107 7z" />
      <path d="M12.8 3.2v2.4M11.6 4.4h2.4" />
    </svg>
  )
}

/** Unique Icon 7 (`auto_learn`): Auto-Detect Learning Radar Pulse. */
export function AutoDetectRadarIcon({ size = 14 }: IconProps): ReactElement {
  return (
    <svg {...baseProps(size)}>
      <circle cx="9" cy="9" r="6.4" />
      <circle cx="9" cy="9" r="3.4" />
      <circle cx="9" cy="9" r="1.1" fill="currentColor" stroke="none" />
      <path d="M9 9l4.2-4.2" />
    </svg>
  )
}

/** Dispatch unique custom icon for any Living Mind tool/event kind. */
export function LivingMindToolIcon({ kind, size = 14 }: { kind: string; size?: number }): ReactElement {
  switch (kind) {
    case 'route':
    case 'lm_route_lobes':
      return <LobeRouteIcon size={size} />
    case 'vault':
    case 'lm_vault_search':
      return <VaultPinboardIcon size={size} />
    case 'verify':
    case 'lm_verify_quotes':
      return <QuoteShieldIcon size={size} />
    case 'memorize':
    case 'lm_memorize':
      return <MemorizeSparkIcon size={size} />
    case 'manage':
    case 'lm_manage_lobes':
      return <CartridgeRackIcon size={size} />
    case 'sleep':
    case 'lm_run_sleep_study':
      return <SleepStudyMoonIcon size={size} />
    case 'auto_learn':
    case 'lm_settings':
      return <AutoDetectRadarIcon size={size} />
    default:
      return <LivingMindBrainIcon size={size} />
  }
}

export function toolDisplayLabel(tool: string): string {
  switch (tool) {
    case 'lm_route_lobes': return 'Wake Lobes'
    case 'lm_vault_search': return 'HippoRAG Vault'
    case 'lm_verify_quotes': return 'Quote Seal'
    case 'lm_memorize': return 'Memorize & Learn'
    case 'lm_manage_lobes': return 'Lobe Rack'
    case 'lm_run_sleep_study': return 'Sleep Study'
    case 'lm_settings': return 'Auto-Learn'
    default: return tool
  }
}
