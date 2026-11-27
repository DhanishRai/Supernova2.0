import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true'

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

export function errorMessage(err, defaultMessage = 'An unexpected error occurred.') {
  if (err?.response?.data?.detail) {
    if (typeof err.response.data.detail === 'string') {
      return err.response.data.detail
    }
    if (Array.isArray(err.response.data.detail)) {
      return err.response.data.detail.map((d) => d.msg || JSON.stringify(d)).join(', ')
    }
    return JSON.stringify(err.response.data.detail)
  }
  if (err?.message) {
    return err.message
  }
  return defaultMessage
}

export default api

