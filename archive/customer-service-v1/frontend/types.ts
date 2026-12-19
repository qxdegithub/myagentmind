export interface WorkflowStage {
  node: string
  status?: string
  latencyMs?: number
  [key: string]: unknown
}

export interface CustomerTicket {
  ticketId: string
  orderId?: string
  category: string
  priority: string
  status: string
  assignedGroup: string
  slaDueAt: string
}

export interface CustomerServiceDashboard {
  customer: { vipLevel: string; accountAgeDays: number }
  orders: Array<{
    orderId: string
    product: string
    amount: number
    paymentStatus: string
    orderStatus: string
    trackingNo?: string
  }>
  tickets: CustomerTicket[]
  refunds: Array<{
    refundId: string
    orderId: string
    amount: number
    status: string
    externalRefundId?: string
  }>
}

export interface CustomerServiceAnswer {
  traceId: string
  intent: string
  confidence: number
  entities: Record<string, unknown>
  answer: string
  tools: string[]
  workingContext: {
    currentOrderId?: string
    currentTicketId?: string
    currentTopic?: string
  }
  ticket?: CustomerTicket
  refund?: {
    orderId: string
    amount: number
    status: string
    externalRefundId?: string
    reason?: string
  }
  requiresHumanReview: boolean
  threadId?: string
  reviewRequest?: {
    orderId: string
    amount: number
    riskLevel: string
    reason: string
  }
  stages: WorkflowStage[]
}
