import { useEffect, useRef } from 'react'
import { init, use } from 'echarts/core'
import type { EChartsCoreOption } from 'echarts/core'
import { CustomChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { useTheme } from './workbench-ui'

use([CustomChart, LineChart, ScatterChart, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent, CanvasRenderer])

export default function ToolChart({ option, description, tall }: { option: EChartsCoreOption; description: string; tall?: boolean }) {
  const element = useRef<HTMLDivElement>(null)
  const instance = useRef<ReturnType<typeof init> | null>(null)
  const theme = useTheme()
  useEffect(() => {
    if (!element.current) return
    const chart = init(element.current, theme === 'dark' ? 'dark' : undefined)
    instance.current = chart
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(element.current)
    return () => {
      observer.disconnect()
      chart.dispose()
      instance.current = null
    }
  }, [theme])
  useEffect(() => instance.current?.setOption({ ...option, backgroundColor: 'transparent',
    textStyle: { fontFamily: 'Inter Variable, Noto Sans SC, sans-serif', ...option.textStyle },
  }, true), [option, theme])
  return <div ref={element} className={`tool-chart${tall ? ' tool-chart-tall' : ''}`} role="img" aria-label={description} />
}
