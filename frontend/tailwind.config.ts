import type { Config } from 'tailwindcss';

const config: Config = {
  // `dark:` prefixes key off the `.dark` class next-themes sets for the Dark
  // tone — in both styles (PRD-244: Classic and Studio each have Light/Dark).
  // The 'class' form, not ['variant', …]: Tailwind 3.3.3's darkVariants knows
  // only 'class' and 'media' (the 'variant' form is 3.4.1+), so ['variant', …]
  // added no dark variant and every dark: class was dead (PRD-259 S-010a).
  darkMode: ['class', '.dark'],
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
    // Class names kept beside their data: a ticket's status dot, a Mission task's border and tint.
    './types/**/*.{js,ts,jsx,tsx,mdx}',
    './lib/**/*.{js,ts,jsx,tsx,mdx}',
    // PRD-288 §10.4: built-in screens live in ee/ when a build has it; a glob for no folder matches nothing.
    './ee/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      // Studio rebrand: add serif + mono font families. Sans stays system default.
      // Use via Tailwind utilities: font-sans (default), font-serif (Studio headlines),
      // font-mono (Studio detail surfaces).
      fontFamily: {
        sans: [
          'ui-sans-serif', 'system-ui', '-apple-system', 'BlinkMacSystemFont',
          '"Segoe UI"', 'Roboto', '"Helvetica Neue"', 'Arial', 'sans-serif',
        ],
        serif: [
          '"Tiempos Headline"', '"Charter"', '"Iowan Old Style"', 'Georgia',
          'ui-serif', 'serif',
        ],
        mono: [
          '"JetBrains Mono"', '"Fira Code"', '"SF Mono"', 'Monaco', 'Consolas',
          '"Liberation Mono"', 'monospace',
        ],
      },
      transitionDuration: {
        '220': '220ms',
      },
      backgroundImage: {
        'gradient-radial': 'radial-gradient(var(--tw-gradient-stops))',
        'gradient-conic': 'conic-gradient(from 180deg at 50% 50%, var(--tw-gradient-stops))',
      },
      borderRadius: {
        lg: 'var(--radius)',
        md: 'calc(var(--radius) - 2px)',
        sm: 'calc(var(--radius) - 4px)',
      },
      // PRD-301 US-202: a Studio look's border width and shadows. --look-border-width and the four
      // --look-shadow-* are set only by the Studio look painter (lib/studio-look/values.ts), while the
      // style is Studio; unset, each falls back to Tailwind's own value, so nothing else changes.
      borderWidth: {
        DEFAULT: 'var(--look-border-width, 1px)',
      },
      boxShadow: {
        sm: 'var(--look-shadow-sm, 0 1px 2px 0 rgb(0 0 0 / 0.05))',
        DEFAULT: 'var(--look-shadow, 0 1px 3px 0 rgb(0 0 0 / 0.1), 0 1px 2px -1px rgb(0 0 0 / 0.1))',
        md: 'var(--look-shadow-md, 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1))',
        lg: 'var(--look-shadow-lg, 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1))',
      },
      colors: {
        background: 'hsl(var(--background))',
        foreground: 'hsl(var(--foreground))',
        card: {
          DEFAULT: 'hsl(var(--card))',
          foreground: 'hsl(var(--card-foreground))',
        },
        popover: {
          DEFAULT: 'hsl(var(--popover))',
          foreground: 'hsl(var(--popover-foreground))',
        },
        primary: {
          DEFAULT: 'hsl(var(--primary))',
          foreground: 'hsl(var(--primary-foreground))',
        },
        secondary: {
          DEFAULT: 'hsl(var(--secondary))',
          foreground: 'hsl(var(--secondary-foreground))',
        },
        muted: {
          DEFAULT: 'hsl(var(--muted))',
          foreground: 'hsl(var(--muted-foreground))',
        },
        accent: {
          DEFAULT: 'hsl(var(--accent))',
          foreground: 'hsl(var(--accent-foreground))',
        },
        destructive: {
          DEFAULT: 'hsl(var(--destructive))',
          foreground: 'hsl(var(--destructive-foreground))',
        },
        success: {
          DEFAULT: 'hsl(var(--success))',
          foreground: 'hsl(var(--success-foreground))',
        },
        warning: {
          DEFAULT: 'hsl(var(--warning))',
          foreground: 'hsl(var(--warning-foreground))',
          ink: 'hsl(var(--warn-ink))',
        },
        info: {
          DEFAULT: 'hsl(var(--info))',
          foreground: 'hsl(var(--info-foreground))',
        },
        running: {
          DEFAULT: 'hsl(var(--running))',
        },
        agent: {
          DEFAULT: 'hsl(var(--agent))',
          foreground: 'hsl(var(--agent-foreground))',
        },
        border: 'hsl(var(--border))',
        input: 'hsl(var(--input))',
        ring: 'hsl(var(--ring))',
        chart: {
          '1': 'hsl(var(--chart-1))',
          '2': 'hsl(var(--chart-2))',
          '3': 'hsl(var(--chart-3))',
          '4': 'hsl(var(--chart-4))',
          '5': 'hsl(var(--chart-5))',
        },
      },
      keyframes: {
        'accordion-down': {
          from: {
            height: '0',
          },
          to: {
            height: 'var(--radix-accordion-content-height)',
          },
        },
        'accordion-up': {
          from: {
            height: 'var(--radix-accordion-content-height)',
          },
          to: {
            height: '0',
          },
        },
        'fade-in': {
          from: {
            opacity: '0',
            transform: 'translateY(10px)',
          },
          to: {
            opacity: '1',
            transform: 'translateY(0)',
          },
        },
        'slide-in': {
          from: {
            transform: 'translateX(-10px)',
            opacity: '0',
          },
          to: {
            transform: 'translateX(0)',
            opacity: '1',
          },
        },
        'pulse-glow': {
          '0%, 100%': {
            boxShadow: '0 0 20px hsla(var(--primary) / 0.1)',
          },
          '50%': {
            boxShadow: '0 0 40px hsla(var(--primary) / 0.3)',
          },
        },
        'glow-pulse': {
          '0%, 100%': {
            boxShadow: '0 0 15px hsla(var(--primary) / 0.2)',
          },
          '50%': {
            boxShadow: '0 0 30px hsla(var(--primary) / 0.4)',
          },
        },
        // PRD-300, the "Tell Auto" bar: the sheen that crosses a tile Auto is changing.
        sheen: {
          from: { backgroundPosition: '150% 0' },
          to: { backgroundPosition: '-150% 0' },
        },
      },
      animation: {
        'accordion-down': 'accordion-down 0.2s ease-out',
        'accordion-up': 'accordion-up 0.2s ease-out',
        'fade-in': 'fade-in 0.5s ease-out',
        'slide-in': 'slide-in 0.3s ease-out',
        'pulse-glow': 'pulse-glow 2s ease-in-out infinite',
        'glow-pulse': 'glow-pulse 2s ease-in-out infinite',
        sheen: 'sheen 1.6s linear infinite',
      },
    },
  },
  plugins: [require('tailwindcss-animate')],
};
export default config;
