<template>
  <div class="p-6">
    <el-card class="mb-4">
      <template #header>
        <div class="flex items-center justify-between">
          <span>系统健康检查</span>
          <el-button type="primary" size="small" @click="refresh">刷新</el-button>
        </div>
      </template>
      <div v-if="loading" class="text-gray-500">加载中...</div>
      <div v-else-if="error" class="text-red-600">错误：{{ error }}</div>
      <div v-else-if="health">
        <p>状态：<el-tag type="success">{{ health.status }}</el-tag></p>
        <p>环境：{{ health.env }}</p>
        <p>版本：{{ health.version }}</p>
        <p>CORS 白名单：{{ (health.cors_origins || []).join(', ') }}</p>
        <p>DB：{{ health.db }} / Mongo：{{ health.mongo }}</p>
      </div>
    </el-card>
    <el-alert title="下一步" type="info" :closable="false" show-icon>
      <template #description>
        <ul class="list-disc pl-5">
          <li>实现用户注册/登录（JWT）与角色权限</li>
          <li>实现视频分片上传与格式校验（MP4/MOV/AVI）</li>
          <li>预处理模块（FFmpeg/Whisper 占位）与多模态特征包</li>
        </ul>
      </template>
    </el-alert>
  </div>
</template>

<script setup lang="ts">
import { onMounted } from 'vue'
import { useAppStore } from './stores/app'

const app = useAppStore()
const refresh = () => app.fetchHealth()
const loading = computed(() => app.loading)
const error = computed(() => app.error)
const health = computed(() => app.health)

onMounted(() => {
  refresh()
})
</script>