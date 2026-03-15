# Design System Document: The Precision Engineer

## 1. Overview & Creative North Star
**Creative North Star: "The Silent Orchestrator"**

This design system is built for the high-stakes environment of grid management. It moves away from the chaotic "neon-glow" tropes of sci-fi dashboards, favoring instead a sophisticated, editorial approach to data density. The aesthetic is anchored in **Architectural Minimalism**—where hierarchy is defined by structural depth and tonal shifts rather than decorative lines. 

By utilizing a "Low-Light/High-Signal" philosophy, we ensure that the operator's cognitive load is minimized. We break the standard "dashboard template" by using intentional asymmetry in data visualization and layering surfaces to create a sense of physical instrumentation. Every element must feel intentional, engineered, and immovable.

---

## 2. Colors & Surface Logic
The palette is a sophisticated mix of charcoal and indigo, optimized for long-term eye comfort in low-light control rooms.

### The "No-Line" Rule
**Explicit Instruction:** Traditional 1px solid borders are prohibited for sectioning. Structural boundaries must be defined solely through background color shifts. To separate a sidebar from a main viewport, use `surface-container-low` against the `surface` background. This creates a "milled" look, as if the UI were carved from a single block of material.

### Surface Hierarchy & Nesting
Depth is achieved through the stacking of Material tokens:
*   **Base Layer:** `surface` (#10141a) or `surface-container-lowest` (#0a0e14) for the global background.
*   **Section Layer:** `surface-container` (#1c2026) for major content areas.
*   **Component Layer:** `surface-container-high` (#262a31) or `surface-container-highest` (#31353c) for cards and interactive modules.

### The Glass & Gradient Rule
While we avoid "glow," we use **Atmospheric Gradients** to provide soul. 
*   **Primary CTAs:** Use a linear gradient from `primary` (#b0c6ff) to `primary_container` (#558dff) at a 135-degree angle.
*   **Glassmorphism:** For floating modals or "always-on-top" telemetry, use `surface_bright` at 60% opacity with a `24px` backdrop blur. This ensures the grid map remains visible beneath the data.

---

## 3. Typography: The Editorial Data Scale
We utilize **Inter** for its neutral, authoritative tone, and **Roboto Mono** (specifically for data points) to ensure numerical alignment.

*   **Display (lg/md):** Reserved for critical grid status (e.g., total load). High-contrast `on_surface` (#dfe2eb).
*   **Headline (sm):** Used for analytical section titles. 
*   **Title (md/sm):** The workhorse for card headers. Always paired with `secondary` (#bdf4ff) accents to denote interactivity.
*   **Body (md/sm):** Used for descriptions. Lean toward `on_surface_variant` (#c2c6d7) to reduce visual noise.
*   **Label (sm):** Set in **Roboto Mono** for all technical telemetry, timestamps, and coordinates. This distinguishes "data" from "UI text."

---

## 4. Elevation & Depth
In this system, elevation is a function of light, not shadows.

*   **The Layering Principle:** Instead of a drop shadow, "lift" a card by moving it from `surface-container-low` to `surface-container-highest`. 
*   **Ambient Shadows:** When a modal must float, use a shadow with a `48px` blur, `0px` offset, and `6%` opacity. Use the `primary` token as the shadow tint color to simulate the subtle color bleed of a high-end display.
*   **The "Ghost Border" Fallback:** If high-density data requires containment, use the `outline_variant` (#424655) at **15% opacity**. It should be felt, not seen.

---

## 5. Components

### Buttons & Inputs
*   **Primary Action:** Gradient-filled (Primary to Primary-Container). `4px` (sm) radius for a "sharp" professional feel. No border.
*   **Secondary Action:** Ghost style. Use `outline` token at 20% opacity. On hover, transition to 100% opacity.
*   **Input Fields:** `surface_container_lowest` background. A bottom-only `2px` stroke using `primary` appears only on focus to indicate readiness.

### High-Density Data Cards
*   **No Dividers:** Forbid the use of horizontal lines. Use `16px` of vertical white space or a shift to `surface_container_low` to separate data rows.
*   **Telemetry Chips:** Small, rectangular `label-sm` containers. Use `secondary_container` (#00e3fd) for "Active" states and `tertiary_container` (#978bae) for "Standby" states.

### Grid-Specific Components
*   **The "Sparkline" Micro-Graph:** Integrated directly into list items. Use the `secondary` (#bdf4ff) color for the line, with no fill, to keep the layout breathable.
*   **Status Indicators:** No glowing pulses. Use a solid `0.5rem` square of `error` (#ffb4ab) for critical alerts. The sharp geometry conveys "Engineering" better than a soft circle.

---

## 6. Do's and Don'ts

### Do
*   **Do** use `tertiary` (Lavender #cdc1e5) for "soft" information like advisory notes or historical logs to separate them from real-time "Electric" data.
*   **Do** prioritize Roboto Mono for any string of numbers.
*   **Do** use asymmetrical layouts (e.g., a wide map with a narrow, high-density telemetry sidebar) to create a custom, professional feel.

### Don't
*   **Don't** use 100% white (#FFFFFF). All "white" text should be `on_surface` (#dfe2eb) to prevent screen glare.
*   **Don't** use rounded corners larger than `0.75rem`. We are building an industrial tool, not a consumer social app.
*   **Don't** use drop shadows on buttons or cards. Use tonal shifts to indicate state changes.
*   **Don't** use "Cyber" glows. If an element needs to stand out, increase its color saturation, not its outer glow.