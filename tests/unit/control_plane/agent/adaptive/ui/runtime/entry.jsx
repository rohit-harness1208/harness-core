// A reference render runtime for the quality probe (test fixture, not production).
// Contract: window.__adaptive.mount({kind, source}, rootEl) -> Promise, resolved after first commit.
// The real frontend bundle (adaptive-frontend) plays this role in production.
import React from 'react';
import { createRoot } from 'react-dom/client';
import { flushSync } from 'react-dom';
import { transform } from 'sucrase';

const h = React.createElement;
export const Card = ({ title, children }) =>
  h('section', { style: { background: 'var(--surface)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 'var(--radius-md)', padding: 'var(--space-4)', margin: 'var(--space-2)' } },
    title ? h('h3', { style: { margin: '0 0 var(--space-2)', fontSize: 'var(--font-size-lg)' } }, title) : null, children);
export const Stack = ({ gap = 'md', children }) =>
  h('div', { style: { display: 'flex', flexDirection: 'column', gap: gap === 'sm' ? 'var(--space-1)' : gap === 'lg' ? 'var(--space-4)' : 'var(--space-2)' } }, children);
export const Row = ({ children }) => h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: 'var(--space-2)', alignItems: 'center' } }, children);
export const Stat = ({ label, value, unit }) =>
  h('div', null,
    h('div', { style: { color: 'var(--text-muted)', fontSize: 'var(--font-size-sm)' } }, label),
    h('div', { style: { fontSize: 'var(--font-size-xl)', fontWeight: 600 } }, value, unit ? ' ' + unit : ''));
export const Badge = ({ tone = 'neutral', children }) =>
  h('span', { style: { background: tone === 'accent' ? 'var(--accent)' : 'var(--surface-alt)', color: tone === 'accent' ? 'var(--accent-contrast)' : 'var(--text)', borderRadius: 'var(--radius-md)', padding: '0 var(--space-2)', fontSize: 'var(--font-size-sm)' } }, children);
export const Text = ({ muted, children }) => h('p', { style: { margin: 0, color: muted ? 'var(--text-muted)' : 'var(--text)', fontSize: 'var(--font-size-md)' } }, children);
export const Button = ({ onClick, children }) =>
  h('button', { onClick, style: { background: 'var(--accent)', color: 'var(--accent-contrast)', border: 0, borderRadius: 'var(--radius-md)', padding: 'var(--space-2) var(--space-4)', fontSize: 'var(--font-size-md)' } }, children);
export const List = ({ items = [] }) => h('ul', { style: { margin: 0, paddingLeft: 'var(--space-4)' } }, items.map((x, i) => h('li', { key: i }, x)));

const DS = { Card, Stack, Row, Stat, Badge, Text, Button, List };
const modules = { react: React, '@design-system': DS };

window.__adaptive = {
  async mount({ source }, el) {
    const { code } = transform(source, { transforms: ['typescript', 'jsx', 'imports'], jsxRuntime: 'classic', production: true });
    const mod = { exports: {} };
    const req = (name) => { if (!(name in modules)) throw new Error('module not available: ' + name); return modules[name]; };
    new Function('require', 'module', 'exports', 'React', code)(req, mod, mod.exports, React);
    const Component = mod.exports.default;
    if (typeof Component !== 'function') throw new Error('no default-exported component');
    const root = createRoot(el);
    flushSync(() => root.render(h(Component, {})));
  },
};
