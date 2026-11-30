/**
 * A semantic automation surface, off unless asked for.
 *
 * Screen coordinates broke every time the layout moved — a step chip shifted
 * when the pipeline grew from five entries to six, and a demo that had been
 * clicking "Prepare" started clicking "Build" without failing. Positions are
 * not a contract; `data-testid` is.
 *
 * Rules, the same ones the viewer's test interface follows:
 *
 *   - absent unless `?titan-test-api=1` or the matching attribute;
 *   - frozen, versioned, and named so nobody mistakes it for a public API;
 *   - reads return plain serialisable snapshots;
 *   - actions dispatch real DOM events on real elements, so they exercise the
 *     same handlers a user would — nothing calls a React setter directly;
 *   - a missing target is an error, never a silent no-op. An automation that
 *     quietly does nothing reports success for a run that never happened.
 */

export const HARNESS_VERSION = 1;

function find(testid: string): HTMLElement {
  const node = document.querySelector<HTMLElement>(`[data-testid="${testid}"]`);
  if (!node) throw new Error(`no element with data-testid="${testid}"`);
  return node;
}

/**
 * Whether a control is on screen right now.
 *
 * Lives here, not in `App.tsx`, because this is the module that is allowed to
 * touch the DOM directly. The shell must never reach into the renderer, and the
 * cheapest way to keep that true is for the shell to contain no DOM queries at
 * all — then "does this file query the DOM" is the same question as "does this
 * file reach into the frame", and one grep answers both.
 */
export function present(testid: string): boolean {
  return document.querySelector(`[data-testid="${testid}"]`) !== null;
}

/**
 * The first control whose test id starts with `prefix`, in **document order**.
 *
 * Document order, not sorted order: the neighbour list is ordered by distance,
 * and sorting its ids as strings put `measure-1003` ahead of `measure-11`, so
 * "the first neighbour" meant an arbitrary one that changed with the frame.
 *
 * A missing target is `null` and the caller must treat it as an error. An
 * automation that quietly does nothing reports success for a run that never
 * happened.
 */
export function firstMatching(prefix: string): string | null {
  const node = document.querySelector<HTMLElement>(`[data-testid^="${prefix}"]`);
  return node?.dataset.testid ?? null;
}

function snapshot<T>(value: T): T {
  return value === undefined ? (null as T) : JSON.parse(JSON.stringify(value));
}

export function installHarness(
  params: URLSearchParams,
  read: () => Record<string, unknown>,
): void {
  const enabled =
    params.get("titan-test-api") === "1" ||
    document.documentElement.dataset.titanTestApi === "1";
  if (!enabled) return;

  (window as unknown as Record<string, unknown>).__titan_test__ =
    Object.freeze({
      version: HARNESS_VERSION,

      /** Everything the harness may assert on. Read-only, copied. */
      getState: () => snapshot(read()),

      /** Whether an action exists, without performing it. */
      exists: (testid: string) =>
        Boolean(document.querySelector(`[data-testid="${testid}"]`)),

      /** The visible text of an element, for assertions about what is shown. */
      textOf: (testid: string) => find(testid).textContent ?? "",

      /** Computed style, so "is it visible" is measured rather than assumed. */
      styleOf: (testid: string, property: string) =>
        getComputedStyle(find(testid)).getPropertyValue(property),

      boxOf: (testid: string) => {
        const r = find(testid).getBoundingClientRect();
        return { x: r.x, y: r.y, width: r.width, height: r.height };
      },

      click: (testid: string) => {
        const node = find(testid);
        node.scrollIntoView({ block: "center" });
        node.click();
        return true;
      },

      hover: (testid: string) => {
        find(testid).dispatchEvent(
          new MouseEvent("mouseenter", { bubbles: false }),
        );
        return true;
      },

      setRange: (testid: string, value: number) => {
        const node = find(testid) as HTMLInputElement;
        // React listens for `input`; setting `.value` alone does not notify it.
        const setter = Object.getOwnPropertyDescriptor(
          HTMLInputElement.prototype, "value",
        )?.set;
        setter?.call(node, String(value));
        node.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
      },

      /** Type into a text input the way a user would, then let React see it. */
      fill: (testid: string, value: string) => {
        const node = find(testid) as HTMLInputElement;
        const setter = Object.getOwnPropertyDescriptor(
          HTMLInputElement.prototype, "value",
        )?.set;
        setter?.call(node, value);
        node.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
      },

      /** Submit the form an element belongs to, the way pressing Enter would. */
      submit: (testid: string) => {
        const node = find(testid);
        const form = node.closest("form");
        if (!form) throw new Error(`${testid} is not inside a form`);
        form.requestSubmit();
        return true;
      },

      listTestIds: () =>
        Array.from(document.querySelectorAll("[data-testid]")).map((n) =>
          n.getAttribute("data-testid"),
        ),

      /** Every visible panel's box, for the overlap check. */
      panels: () =>
        Array.from(document.querySelectorAll<HTMLElement>(".panel, .timeline, .strip, .topbar, .rail, .orbit"))
          .map((n) => {
            const r = n.getBoundingClientRect();
            return {
              cls: n.className.split(" ")[0],
              x: r.x, y: r.y, width: r.width, height: r.height,
            };
          })
          .filter((b) => b.width > 0 && b.height > 0),

      /** Any `var(--x)` the stylesheet uses that the document cannot resolve. */
      unresolvedCssVariables: () => {
        const root = getComputedStyle(document.documentElement);
        const css = Array.from(document.styleSheets)
          .flatMap((sheet) => {
            try {
              return Array.from(sheet.cssRules).map((rule) => rule.cssText);
            } catch {
              return [];
            }
          })
          .join("\n");
        const used = new Set(
          Array.from(css.matchAll(/var\((--[a-z-]+)\)/g)).map((m) => m[1]),
        );
        return Array.from(used).filter(
          (name) => root.getPropertyValue(name).trim() === "",
        );
      },
    });
}
