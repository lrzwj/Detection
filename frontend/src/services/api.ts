import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000/api',
  timeout: 5000
})

// 可按需在此添加请求/响应拦截器（携带 JWT 等）
export default api