import { createBrowserRouter } from 'react-router'
import { Layout } from './components/Layout'
import { Ask } from './pages/Ask'

export const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: '/', element: <Ask /> },
      { path: '/trazas', lazy: async () => ({ Component: (await import('./pages/Traces')).Traces }) },
      { path: '/evaluacion', lazy: async () => ({ Component: (await import('./pages/Evaluation')).Evaluation }) },
    ],
  },
])
