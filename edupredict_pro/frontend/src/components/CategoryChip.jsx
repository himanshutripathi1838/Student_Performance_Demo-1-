import React from 'react'

export default function CategoryChip({ category, small = false }) {
  const cls =
    category === 'Good'
      ? 'chip-good'
      : category === 'At Risk'
        ? 'chip-risk'
        : 'chip-average'

  return <span className={`${small ? 'chip-sm' : 'chip'} ${cls}`}>{category}</span>
}
