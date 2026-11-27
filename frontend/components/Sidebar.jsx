import React from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Sidebar as ShadcnSidebar,
  SidebarHeader,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupLabel,
  SidebarGroupContent,
  SidebarMenu,
  SidebarMenuItem,
  SidebarMenuButton,
  SidebarRail,
} from '@/components/ui/sidebar'
import { Badge } from '@/components/ui/badge'
import { useWorkspace } from '@/context/WorkspaceContext'
import {
  LayoutDashboard,
  Network,
  BrainCircuit,
  MessageSquareText,
  GraduationCap,
  Layers,
  FileText,
} from 'lucide-react'

const navItems = [
  {
    title: 'Dashboard',
    path: '/',
    icon: LayoutDashboard,
  },
  {
    title: 'Knowledge Map',
    path: '/knowledge-map',
    icon: Network,
  },
  {
    title: 'Research Intelligence',
    path: '/research',
    icon: BrainCircuit,
  },
  {
    title: 'Knowledge Assistant',
    path: '/assistant',
    icon: MessageSquareText,
  },
  {
    title: 'Learning & Quiz',
    path: '/learning',
    icon: GraduationCap,
  },
]

export function AppSidebar() {
  const location = useLocation()
  const { documents, documentSetId } = useWorkspace()

  const completedCount = documents.filter((d) => d.status === 'completed').length

  return (
    <ShadcnSidebar collapsible="offcanvas" className="border-r-2 border-border bg-background">
      <SidebarHeader className="border-b-2 border-border p-4">
        <div className="flex items-center gap-2">
          <div className="flex size-9 items-center justify-center rounded-base border-2 border-border bg-main font-heading shadow-shadow">
            RK
          </div>
          <div className="flex flex-col">
            <span className="font-heading text-sm leading-none">RapKnow</span>
            <span className="text-xs text-muted-foreground mt-0.5">Research Workspace</span>
          </div>
        </div>
      </SidebarHeader>

      <SidebarContent className="p-2">
        <SidebarGroup>
          <SidebarGroupLabel className="text-xs uppercase tracking-wider text-muted-foreground font-heading mb-1">
            Workspace
          </SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {navItems.map((item) => {
                const Icon = item.icon
                const isActive = location.pathname === item.path

                return (
                  <SidebarMenuItem key={item.path}>
                    <SidebarMenuButton
                      render={<NavLink to={item.path} />}
                      isActive={isActive}
                      className={`font-base ${
                        isActive
                          ? 'bg-main text-main-foreground border-2 border-border shadow-shadow hover:translate-x-0'
                          : 'hover:bg-secondary-background'
                      }`}
                    >
                      <Icon className="size-4" />
                      <span>{item.title}</span>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                )
              })}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter className="border-t-2 border-border p-3 space-y-2">
        <div className="flex items-center justify-between text-xs font-base text-foreground">
          <span className="flex items-center gap-1.5">
            <Layers className="size-3.5" />
            Set: {documentSetId}
          </span>
          <Badge variant="neutral" className="text-xs">
            <FileText className="size-3 mr-1" />
            {completedCount}/{documents.length}
          </Badge>
        </div>
      </SidebarFooter>

      <SidebarRail />
    </ShadcnSidebar>
  )
}

export default AppSidebar

