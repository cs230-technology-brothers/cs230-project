// @vitest-environment node
import { ESLint } from "eslint";
import tseslint from "typescript-eslint";
import { describe, expect, it } from "vitest";
import { bannedSyntax } from "../../eslint.banned";

// Parser and rule list only: the type-aware rules of eslint.config.ts need the project, not a text snippet.
const eslint = new ESLint({
  overrideConfigFile: true,
  overrideConfig: [
    {
      files: ["**/*.tsx"],
      languageOptions: { parser: tseslint.parser },
      rules: { "no-restricted-syntax": ["error", ...bannedSyntax] },
    },
  ],
});

async function messages(code: string) {
  const [result] = await eslint.lintText(code, { filePath: "snippet.tsx" });
  return result?.messages ?? [];
}

describe("HTML injection ban", () => {
  it.each([
    ["dangerouslySetInnerHTML prop", "const a = <div dangerouslySetInnerHTML={{ __html: x }} />;"],
    ["innerHTML assignment", "el.innerHTML = x;"],
    ["outerHTML assignment", "el.outerHTML = x;"],
    ["computed innerHTML", "el['innerHTML'] = x;"],
    ["insert adjacent HTML call", "el.insertAdjacentHTML('beforeend', x);"],
    ["destructured innerHTML", "const { innerHTML } = el;"],
    ["document.write", "document.write(x);"],
    ["srcDoc prop (React spelling)", "const a = <iframe srcDoc={x} />;"],
    ["srcdoc prop (HTML spelling)", "const a = <iframe srcdoc={x} />;"],
    ["srcDoc property", "el.srcDoc = x;"],
  ])("rejects %s", async (_name, code) => {
    const found = await messages(code);
    expect(found.length).toBeGreaterThan(0);
    expect(found.every((m) => m.ruleId === "no-restricted-syntax")).toBe(true);
  });

  it("accepts text rendering", async () => {
    expect(await messages("const a = <code>{command}</code>; el.textContent = x;")).toEqual([]);
  });
});
