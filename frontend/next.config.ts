import type { NextConfig } from 'next';

// The browser uses same-origin /api paths; Next forwards them to FastAPI.
// This avoids CORS and works when the frontend is behind a preview proxy.
const backend = (process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
const nextConfig: NextConfig = {
  // Keep development and production builds from overwriting each other's runtime chunks.
  distDir: process.env.NODE_ENV === 'development' ? '.next-dev' : '.next',
  async rewrites() {
    return [{ source: '/api/:path*', destination: `${backend}/api/:path*` }];
  },
  allowedDevOrigins: ['*.e2b.app'],
};
export default nextConfig;
