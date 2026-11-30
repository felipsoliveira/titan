/**
 * A very small Markdown renderer for the copilot's answers.
 *
 * Models answer in Markdown; showing the asterisks and backticks raw reads as
 * broken. This handles exactly what they use in practice — paragraphs, bold,
 * italics, inline code, fenced code, bullet and numbered lists, headings — and
 * builds React elements, never HTML strings, so nothing the model writes can
 * become markup or script. Links are not rendered as links: an answer should
 * not be able to put a clickable address in front of the user.
 */

import type { ReactNode } from "react";

function inline(text: string, keyBase: string): ReactNode[] {
  const out: ReactNode[] = [];
  const pattern = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(\*[^*\n]+\*)/g;
  let last = 0;
  let index = 0;
  for (let match = pattern.exec(text); match; match = pattern.exec(text)) {
    if (match.index > last) out.push(text.slice(last, match.index));
    const token = match[0];
    const key = `${keyBase}-${index++}`;
    if (token.startsWith("`")) out.push(<code key={key}>{token.slice(1, -1)}</code>);
    else if (token.startsWith("**")) out.push(<strong key={key}>{token.slice(2, -2)}</strong>);
    else out.push(<em key={key}>{token.slice(1, -1)}</em>);
    last = match.index + token.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

export function renderMarkdown(source: string): ReactNode {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let paragraph: string[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  let fence: string[] | null = null;
  let key = 0;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const id = `p${key++}`;
    blocks.push(<p key={id}>{inline(paragraph.join(" "), id)}</p>);
    paragraph = [];
  };
  const flushList = () => {
    if (!list) return;
    const id = `l${key++}`;
    const items = list.items.map((item, i) => <li key={i}>{inline(item, `${id}-${i}`)}</li>);
    blocks.push(list.ordered ? <ol key={id}>{items}</ol> : <ul key={id}>{items}</ul>);
    list = null;
  };

  for (const line of lines) {
    if (fence) {
      if (line.trim().startsWith("```")) {
        blocks.push(<pre key={`f${key++}`}><code>{fence.join("\n")}</code></pre>);
        fence = null;
      } else fence.push(line);
      continue;
    }
    if (line.trim().startsWith("```")) { flushParagraph(); flushList(); fence = []; continue; }

    const bullet = /^\s*[-*]\s+(.*)$/.exec(line);
    const numbered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    const heading = /^#{1,4}\s+(.*)$/.exec(line);

    if (bullet || numbered) {
      flushParagraph();
      const ordered = Boolean(numbered);
      if (!list || list.ordered !== ordered) { flushList(); list = { ordered, items: [] }; }
      list.items.push((bullet ?? numbered)![1]);
    } else if (heading) {
      flushParagraph(); flushList();
      const id = `h${key++}`;
      blocks.push(<p key={id} className="md-heading">{inline(heading[1], id)}</p>);
    } else if (!line.trim()) {
      flushParagraph(); flushList();
    } else {
      flushList();
      paragraph.push(line.trim());
    }
  }
  if (fence) blocks.push(<pre key={`f${key++}`}><code>{fence.join("\n")}</code></pre>);
  flushParagraph(); flushList();
  return <>{blocks}</>;
}
