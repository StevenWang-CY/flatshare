// The agent writes Markdown. This reads what its messages use of it: paragraphs, headings, lists and code, and within a
// line code and strong words. Whatever else there is stays as it was written.

const MARKS = /`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\([^)\s]+\)/g
const ITEM = /^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/

// A line as a list of strings and of { tag, parts }.
export function inline(text) {
  const parts = []
  let at = 0
  for (const mark of text.matchAll(MARKS)) {
    parts.push(text.slice(at, mark.index))
    const [all, code, strong, link] = mark
    parts.push(code ? { tag: 'code', parts: [code] } : strong ? { tag: 'b', parts: inline(strong) } : link)
    at = mark.index + all.length
  }
  return [...parts, text.slice(at)].filter(Boolean)
}

// A message as a list of { tag, parts }. The parts of a list are its items, and those of an item a line. A numbered list
// that goes on after something else says where it starts.
export function prose(text) {
  const blocks = []
  let open = null // the block that the next line may belong to
  const begin = (tag, parts, start) => blocks.push(open = { tag, parts, ...(start > 1 && { start }) })
  for (const line of text.split('\n')) {
    const item = line.match(ITEM)
    if (/^\s*```/.test(line)) open = open?.tag === 'pre' ? null : begin('pre', []) && open
    else if (open?.tag === 'pre') open.parts.push(line + '\n')
    else if (!line.trim()) open = open?.tag === 'p' ? null : open // a list may go on after an empty line
    else if (/^#+\s/.test(line)) { begin('h3', [line.replace(/^#+\s+/, '')]); open = null }
    else if (item) {
      const tag = item[1] ? 'ol' : 'ul'
      if (open?.tag !== tag) begin(tag, [], Number(item[1]))
      open.parts.push(item[2])
    } else if (open && (open.tag === 'p' || /^\s/.test(line))) open.parts[open.parts.length - 1] += '\n' + line.trim()
    else begin('p', [line.trim()])
  }
  return blocks.map(({ parts, ...block }) => ({
    ...block,
    parts: block.tag === 'pre' ? [parts.join('').trimEnd()] : ['p', 'h3'].includes(block.tag) ? inline(parts[0]) : parts.map(part => ({ tag: 'li', parts: inline(part) })),
  }))
}
