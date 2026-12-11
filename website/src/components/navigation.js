import React from 'react'
import PropTypes from 'prop-types'
import classNames from 'classnames'

import Link from './link'
import Icon from './icon'
import classes from '../styles/navigation.module.sass'
import siteMetadata from '../../meta/site.json'

const repositoryUrl = `https://github.com/${siteMetadata.repo}`

const isActiveRoute = (url, slug) => slug === url || slug.startsWith(`${url}/`)

export default function Navigation({ title, items = [], slug = '/', children }) {
    return (
        <nav className={classes.root} aria-label="文档导航">
            <Link to="/" aria-label={title} noLinkLayout>
                <span className={classes.title}>
                    {title}
                </span>
            </Link>
            <div className={classes.menu}>
                <ul className={classes.list}>
                    {items.map(({ text, url }) => {
                        const isActive = isActiveRoute(url, slug)
                        return (
                            <li
                                key={url}
                                className={classNames(classes.item, {
                                    [classes['is-active']]: isActive,
                                })}
                            >
                                <Link to={url} aria-current={slug === url ? 'page' : undefined} noLinkLayout>
                                    {text}
                                </Link>
                            </li>
                        )
                    })}
                </ul>
            </div>
            <Link to={repositoryUrl} className={classes.github} aria-label="GitHub" noLinkLayout>
                <Icon name="github" width={18} inline />
                <span>GitHub</span>
            </Link>
            {children}
        </nav>
    )
}

Navigation.propTypes = {
    title: PropTypes.string.isRequired,
    items: PropTypes.array,
    slug: PropTypes.string,
    children: PropTypes.node,
}
