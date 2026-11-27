import React from 'react'
import { Routes, Route } from 'react-router-dom'
import { WorkspaceProvider } from '@/context/WorkspaceContext'
import { Toaster } from '@/components/ui/toast'
import { SidebarProvider, SidebarInset } from '@/components/ui/sidebar'
import { ErrorBoundary } from '@/components/ErrorBoundary'
import { Navbar } from '@/components/Navbar'
import { AppSidebar } from '@/components/Sidebar'
import { Dashboard } from '@/pages/Dashboard'
import { KnowledgeMap } from '@/pages/KnowledgeMap'
import { ResearchIntelligence } from '@/pages/ResearchIntelligence'
import { Assistant } from '@/pages/Assistant'
import { LearningWorkspace } from '@/pages/LearningWorkspace'

export function App() {
  return (
    <WorkspaceProvider>
      <Toaster />
      <SidebarProvider defaultOpen={true}>
        <div className="flex min-h-screen w-full bg-background text-foreground antialiased font-base">
          <AppSidebar />
          <SidebarInset className="flex flex-1 flex-col min-w-0 bg-background">
            <Navbar />
            <main className="flex-1 w-full max-w-7xl mx-auto p-4 md:p-6 lg:p-8">
              <ErrorBoundary>
                <Routes>
                  <Route path="/" element={<Dashboard />} />
                  <Route path="/knowledge-map" element={<KnowledgeMap />} />
                  <Route path="/research" element={<ResearchIntelligence />} />
                  <Route path="/assistant" element={<Assistant />} />
                  <Route path="/learning" element={<LearningWorkspace />} />
                </Routes>
              </ErrorBoundary>
            </main>
          </SidebarInset>
        </div>
      </SidebarProvider>
    </WorkspaceProvider>
  )
}

export default App