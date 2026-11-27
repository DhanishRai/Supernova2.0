import React from 'react'
import { SidebarTrigger } from '@/components/ui/sidebar'
import { Badge } from '@/components/ui/badge'
import { USE_MOCK } from '@/services/api'
import { BookOpen, Sparkles } from 'lucide-react'

export function Navbar() {
  return (
    <header className="sticky top-0 z-30 flex h-14 w-full items-center justify-between border-b-2 border-border bg-background px-4 shadow-sm">
      <div className="flex items-center gap-3">
        <SidebarTrigger />
        <div className="flex items-center gap-2">
          <BookOpen className="size-5 text-foreground" />
          <h1 className="text-base font-heading tracking-tight sm:text-lg">
            Rapid Knowledge Internalization
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-2">
        {USE_MOCK ? (
          <Badge variant="neutral" className="border-2 border-border font-medium">
            <Sparkles className="size-3 mr-1" />
            Mock mode
          </Badge>
        ) : (
          <Badge variant="default" className="border-2 border-border bg-main font-medium">
            API connected
          </Badge>
        )}
      </div>
    </header>
  )
}

export default Navbar

