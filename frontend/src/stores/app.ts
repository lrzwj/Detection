import { defineStore } from 'pinia'
import api from '../services/api'

export const useAppStore = defineStore('app', {
  state: () => ({
    health: null as null | Record<string, any>,
    loading: false,
    error: ''
  }),
  actions: {
    async fetchHealth() {
      this.loading = true
      this.error = ''
      try {
        const res = await api.get('/health')
        this.health = res.data
      } catch (e: any) {
        this.error = e?.message || '获取健康状态失败'
      } finally {
        this.loading = false
      }
    }
  }
})