import { formatINR, shortINR, pct } from '../lib/format.js'

test('formats rupees in lakh and crore', () => {
  expect(formatINR(498000)).toBe('₹4.98 Lakh')
  expect(formatINR(12500000)).toBe('₹1.25 Crore')
  expect(formatINR(45000)).toBe('₹45,000')
  expect(formatINR(1234567, { compact: false })).toBe('₹12,34,567')
  expect(formatINR(null)).toBe('—')
})

test('short labels and percentages', () => {
  expect(shortINR(450000)).toBe('4.5L')
  expect(shortINR(25000000)).toBe('2.5Cr')
  expect(pct(9.567)).toBe('9.6%')
})
