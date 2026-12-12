import React from 'react';

const eventLabels = {
  worker_failure_recovery: '故障诊断与修复',
  worker_failed: '工具执行失败',
  worker_validation_failed: '结果检查失败',
  worker_uncertain: '执行状态待核对',
  worker_recovery_ready: '恢复条件待核对',
  worker_receipt_reconciliation_blocked: '执行回执待核对',
  worker_stalled: '节点进展待核对',
  worker_resource_review_required: '资源申请待审核',
  worker_prefinish: '结果待验收',
  worker_completed: '节点执行完成',
  worker_scientific_owner_review: '科学结果复核',
  workflow_activation_blocked: '计划激活受阻',
};

const receiptLabels = {
  pending: '待接收',
  processing: '处理中',
  delivered: '已接收',
  retry: '等待重试',
  waiting_user: '等待用户',
  obsolete: '已过期',
};

function receiptLabel(status) {
  return Object.hasOwn(receiptLabels, status) ? receiptLabels[status] : '暂无回执';
}

export default function AgentHandoffs({ events = [] }) {
  const rows = Array.isArray(events)
    ? events.filter(event => event && typeof event.event_id === 'string' && Object.hasOwn(eventLabels, event.kind)).slice(-4).reverse()
    : [];
  if (!rows.length) return null;
  return (
    <section className="runtime-section" aria-label="最近的智能体交接">
      <div className="runtime-section-title">最近的智能体交接</div>
      <table className="runtime-handoffs">
        <thead><tr><th scope="col">事件</th><th scope="col">监督回执</th><th scope="col">主智能体回执</th></tr></thead>
        <tbody>{rows.map(event => (
          <tr key={event.event_id}>
            <th scope="row">{eventLabels[event.kind]}</th>
            <td>{receiptLabel(event.supervisor)}</td>
            <td>{receiptLabel(event.main_chat)}</td>
          </tr>
        ))}</tbody>
      </table>
    </section>
  );
}
