import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import Estimator from '../pages/Estimator.jsx'

const options = {
  brands: {
    Maruti: { count: 10, models: { Swift: { count: 8, fuel_types: ['Petrol'], transmissions: ['Manual'], typical: { mileage: 21.2, engine: 1197, max_power: 82, seats: 5 } } } },
  },
  fuel_type: ['Diesel', 'Petrol'], transmission_type: ['Automatic', 'Manual'], seller_type: ['Dealer', 'Individual'],
  input_schema: {
    brand: { type: 'string', required: true }, model: { type: 'string', required: false },
    seller_type: { type: 'string', required: true, allowed: ['Dealer', 'Individual'] },
    fuel_type: { type: 'string', required: true, allowed: ['Diesel', 'Petrol'] },
    transmission_type: { type: 'string', required: true, allowed: ['Automatic', 'Manual'] },
    vehicle_age: { type: 'integer', required: true, min: 0, max: 30 },
    km_driven: { type: 'number', required: true, min: 0, max: 1000000 },
    mileage: { type: 'number', required: false, min: 3, max: 40 }, engine: { type: 'number', required: false, min: 600, max: 7000 },
    max_power: { type: 'number', required: false, min: 30, max: 700 }, seats: { type: 'integer', required: false, min: 2, max: 10 },
  },
}
const prediction = {
  price: 498000, price_exact: 498123, currency: 'INR',
  interval: { low: 420000, high: 590000, level: 0.8, method: 'conformal', validated_test_coverage: 81 },
  factors: [{ feature: 'vehicle_age', label: 'Vehicle age', value: 5, log_contribution: -0.2, effect_pct: -18, direction: 'down' }],
  baseline_price: 550000, inputs_used: {}, warnings: [], model_version: '2.0.0', model_name: 'CatBoost',
}

test('loads options, validates, posts payload and shows the estimate', async () => {
  const calls = []
  global.fetch = vi.fn(async (url, opts) => {
    calls.push([url, opts])
    const body = url.endsWith('/options') ? options : prediction
    return { ok: true, status: 200, json: async () => body }
  })
  render(<MemoryRouter><Estimator /></MemoryRouter>)
  await screen.findByLabelText('Brand')
  expect(screen.getByLabelText('Model').value).toBe('Swift')

  // invalid age is caught client-side, no request sent
  fireEvent.change(document.getElementById('age'), { target: { value: '45' } })
  fireEvent.click(screen.getByRole('button', { name: /estimate price/i }))
  expect(await screen.findByText('0 - 30')).toBeInTheDocument()
  expect(calls.filter(([u]) => u.endsWith('/predict'))).toHaveLength(0)

  fireEvent.change(document.getElementById('age'), { target: { value: '5' } })
  fireEvent.click(screen.getByRole('button', { name: /estimate price/i }))
  await waitFor(() => expect(screen.getByTestId('price')).toHaveTextContent('₹4.98 Lakh'))
  const [, opts] = calls.find(([u]) => u.endsWith('/predict'))
  const sent = JSON.parse(opts.body)
  expect(sent).toMatchObject({ brand: 'Maruti', model: 'Swift', vehicle_age: 5, engine: 1197, fuel_type: 'Petrol' })
  expect(screen.getByText(/not a valuation/i)).toBeInTheDocument()
})

test('shows API validation errors', async () => {
  global.fetch = vi.fn(async (url) => url.endsWith('/options')
    ? { ok: true, status: 200, json: async () => options }
    : { ok: false, status: 422, json: async () => ({ detail: 'Invalid input', errors: [{ field: 'km_driven', message: 'must be between 0 and 1,000,000' }] }) })
  render(<MemoryRouter><Estimator /></MemoryRouter>)
  await screen.findByLabelText('Brand')
  fireEvent.click(screen.getByRole('button', { name: /estimate price/i }))
  expect(await screen.findByText('must be between 0 and 1,000,000')).toBeInTheDocument()
})
