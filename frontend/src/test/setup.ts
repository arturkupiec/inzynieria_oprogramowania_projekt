import '@testing-library/jest-dom/vitest';
import { expect } from 'vitest';
import * as matchers from 'vitest-axe/matchers';

expect.extend(matchers);

if (!HTMLCanvasElement.prototype.getContext || true) {
  HTMLCanvasElement.prototype.getContext = (() => null) as never;
}
