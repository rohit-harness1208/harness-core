// Reads a JSON array of JS/JSX sources on stdin; writes, for each, what a real
// JavaScript parser (@babel/parser, from the adaptive-frontend checkout's
// node_modules) says is CODE in it: identifiers, string/template values, regex
// literals. The differential fuzz test checks that the Python tokenizer sees at
// least all of that (a name or string it does not see is one the gate would miss).
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const dir = process.env.ADAPTIVE_FRONTEND_DIR;
const require = createRequire(dir + "/package.json");
const { parse } = require("@babel/parser");

const sources = JSON.parse(readFileSync(0, "utf8"));
const out = sources.map((src) => {
  let ast;
  try {
    ast = parse(src, { sourceType: "module", plugins: ["jsx"], errorRecovery: false });
  } catch (e) {
    return { ok: false };
  }
  const ids = new Set(), strings = new Set(), templates = new Set(), regexes = new Set();
  const walk = (n) => {
    if (!n || typeof n !== "object") return;
    if (Array.isArray(n)) return n.forEach(walk);
    switch (n.type) {
      case "Identifier": ids.add(n.name); break;
      case "JSXIdentifier": n.name.split(/[.:-]/).forEach((p) => ids.add(p)); break;
      case "StringLiteral": strings.add(n.value); break;
      // a directive's value is its raw text, not the cooked string: not compared
      case "TemplateElement": templates.add(n.value.cooked ?? ""); break;
      case "RegExpLiteral": regexes.add("/" + n.pattern + "/" + n.flags); break;
    }
    for (const k of Object.keys(n)) {
      if (k === "loc" || k === "extra" || k === "leadingComments" || k === "trailingComments" || k === "innerComments" || k === "comments" || k === "tokens") continue;
      walk(n[k]);
    }
  };
  walk(ast.program);
  return { ok: true, ids: [...ids], strings: [...strings], templates: [...templates], regexes: [...regexes] };
});
process.stdout.write(JSON.stringify(out));
