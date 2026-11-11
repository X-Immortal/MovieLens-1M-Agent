import axios, { AxiosRequestConfig } from 'axios';

const client = axios.create({
  headers: { 'Content-Type': 'application/json' },
  timeout: 30000,
});

export async function api<T>(url: string, config: AxiosRequestConfig = {}): Promise<T> {
  try {
    const response = await client.request<T>({ url, ...config });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      const detail = error.response?.data as { error?: string } | undefined;
      throw new Error(detail?.error || `请求失败：HTTP ${error.response?.status || '网络错误'}`);
    }
    throw error instanceof Error ? error : new Error('请求失败。');
  }
}

export const get = <T>(url: string) => api<T>(url);
export const post = <T>(url: string, data: unknown) => api<T>(url, { method: 'POST', data });
export const remove = <T>(url: string) => api<T>(url, { method: 'DELETE' });
