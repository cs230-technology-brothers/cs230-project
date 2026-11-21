// Untrusted text (commands, hostnames, usernames) must reach the DOM as text nodes only (architecture.md section 6).
const names =
  "dangerouslySetInnerHTML|innerHTML|outerHTML|insertAdjacentHTML|insertAdjacentElement|srcdoc|srcDoc";

export const bannedSyntax = [
  {
    selector: `Identifier[name=/^(${names})$/]`,
    message: "HTML injection APIs are banned: render untrusted text as React text nodes.",
  },
  {
    selector: `JSXIdentifier[name=/^(${names})$/]`,
    message: "HTML injection APIs are banned: render untrusted text as React text nodes.",
  },
  {
    selector: `Literal[value=/^(${names})$/]`,
    message: "HTML injection APIs are banned: render untrusted text as React text nodes.",
  },
  {
    selector: "MemberExpression[object.name='document'][property.name=/^(write|writeln)$/]",
    message: "document.write is banned.",
  },
];
